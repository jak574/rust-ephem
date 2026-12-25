"""Names given to constraints: reported in place of the tags derived from
their types, wherever a result names the rule behind a violation."""

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from rust_ephem import (
    AndConstraint,
    BoresightOffsetConstraint,
    Constraint,
    EarthLimbConstraint,
    MoonConstraint,
    NotConstraint,
    SAAConstraint,
    SunConstraint,
    TLEEphemeris,
)
from rust_ephem.constraint_toml import parse_constraint_toml
from rust_ephem.constraints import (
    AtLeastConstraint,
    CombinedConstraintConfig,
    ConstraintConfig,
)

TLE1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
TLE2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
BEGIN = datetime(2024, 1, 1, tzinfo=timezone.utc)
N_ROWS = 181
RA, DEC = 320.0, -20.0
POLYGON = [(-90.0, -50.0), (40.0, -50.0), (40.0, 0.0), (-90.0, 0.0)]


@pytest.fixture(scope="module")
def ephem(ensure_planetary_data: None) -> TLEEphemeris:
    return TLEEphemeris(TLE1, TLE2, BEGIN, BEGIN + timedelta(minutes=N_ROWS - 1), 60)


def sun(angle: float = 45.0, name: str | None = None) -> SunConstraint:
    return SunConstraint(min_angle=angle, name=name)


def earth(angle: float = 15.0, name: str | None = None) -> EarthLimbConstraint:
    return EarthLimbConstraint(min_angle=angle, name=name)


def moon(name: str | None = None) -> MoonConstraint:
    return MoonConstraint(min_angle=30.0, name=name)


def saa(name: str | None = None) -> SAAConstraint:
    return SAAConstraint(polygon=POLYGON, name=name)


def offset(
    inner: ConstraintConfig, name: str | None = None
) -> BoresightOffsetConstraint:
    return BoresightOffsetConstraint(constraint=inner, pitch_deg=20.0, name=name)


def negated(inner: ConstraintConfig, name: str | None = None) -> NotConstraint:
    return NotConstraint(constraint=inner, name=name)


# A named tree, the same tree unnamed, and the tags the names replace.
CASES: dict[str, tuple[ConstraintConfig, ConstraintConfig, dict[str, str]]] = {
    "leaf": (earth(name="limb"), earth(), {"earth_limb": "limb"}),
    "flat": (
        earth(name="limb") & earth(40.0) & sun(name="keepout") & saa(name="belt"),
        earth() & earth(40.0) & sun() & saa(),
        {"earth_limb": "limb", "sun": "keepout", "saa": "belt"},
    ),
    "nested": (
        earth() & (earth(40.0, name="wide") | moon()) & (sun() ^ sun(90.0, "far")),
        earth() & (earth(40.0) | moon()) & (sun() ^ sun(90.0)),
        {"earth_limb_2": "wide", "sun_2": "far"},
    ),
    "generated_names_swapped": (
        earth(name="earth_limb_2") & earth(40.0, name="earth_limb"),
        earth() & earth(40.0),
        {"earth_limb": "earth_limb_2", "earth_limb_2": "earth_limb"},
    ),
    "negated_leaf": (
        ~earth(name="lit") & sun(),
        ~earth() & sun(),
        {"not.earth_limb": "not.lit"},
    ),
    "named_negation": (
        negated(earth(), name="shadow") & sun(),
        ~earth() & sun(),
        {"not.earth_limb": "shadow"},
    ),
    "named_offset": (
        offset(earth(), name="telescope") & sun(name="keepout"),
        offset(earth()) & sun(),
        {"earth_limb": "telescope", "sun": "keepout"},
    ),
    "inside_offset": (
        offset(earth(name="limb") & moon()) | ~offset(earth(40.0), name="finder"),
        offset(earth() & moon()) | ~offset(earth(40.0)),
        {"earth_limb": "limb", "not.earth_limb": "not.finder"},
    ),
    "at_least": (
        AtLeastConstraint(
            min_violated=2, constraints=[earth(name="limb"), earth(40.0), sun()]
        ),
        AtLeastConstraint(min_violated=2, constraints=[earth(), earth(40.0), sun()]),
        {"earth_limb": "limb"},
    ),
}

case = pytest.mark.parametrize("case", list(CASES))


Causes = list[tuple[list[str] | None, list[str] | None]]


def causes(windows: Sequence[Any]) -> Causes:
    return [(window.start_cause, window.end_cause) for window in windows]


def renamed(windows: Sequence[Any], names: dict[str, str]) -> Causes:
    """The causes of ``windows`` with the tags in ``names`` replaced."""

    def rename(tags: list[str] | None) -> list[str] | None:
        return None if tags is None else sorted(names.get(tag, tag) for tag in tags)

    return [
        (rename(window.start_cause), rename(window.end_cause)) for window in windows
    ]


def sorted_causes(windows: Sequence[Any]) -> Causes:
    return renamed(windows, {})


def assert_values_renamed(
    named_keys: dict[str, list[str]],
    named_values: Mapping[str, Any],
    plain_keys: dict[str, list[str]],
    plain_values: Mapping[str, Any],
    names: dict[str, str],
) -> None:
    """A named constraint's values are keyed ``<name>.<value>``; the rest keep
    their keys. ``cause_value_keys`` follows the keys of the values."""
    assert set(named_keys) == {names.get(tag, tag) for tag in plain_keys}
    assert sorted(key for keys in named_keys.values() for key in keys) == sorted(
        named_values
    )
    for tag, keys in plain_keys.items():
        reported = names.get(tag, tag)
        if tag in names:
            name = reported.removeprefix("not.")
            expected = [f"{name}.{key.rsplit('.', 1)[-1]}" for key in keys]
        else:
            expected = keys
        assert named_keys[reported] == expected
        for key, plain_key in zip(expected, keys, strict=True):
            np.testing.assert_array_equal(named_values[key], plain_values[plain_key])


@case
@pytest.mark.parametrize("apparent", [False, True])
@pytest.mark.parametrize("target_roll", [None, 30.0])
def test_window_causes_carry_names(
    ephem: TLEEphemeris, case: str, apparent: bool, target_roll: float | None
) -> None:
    named, plain, names = CASES[case]
    kwargs: dict[str, Any] = {"apparent": apparent, "target_roll": target_roll}
    result = named.evaluate(ephem, RA, DEC, n_roll_samples=12, **kwargs)
    expected = plain.evaluate(ephem, RA, DEC, n_roll_samples=12, **kwargs)
    assert result.constraint_array == expected.constraint_array
    assert sorted_causes(result.visibility) == renamed(expected.visibility, names)
    assert_values_renamed(
        result.cause_value_keys,
        result.constraint_values,
        expected.cause_value_keys,
        expected.constraint_values,
        names,
    )


def test_window_causes_name_the_rule_that_closed_them(ephem: TLEEphemeris) -> None:
    tree = earth(name="limb") & sun(name="keepout")
    windows = tree.evaluate(ephem, RA, DEC).visibility
    assert len(windows) > 1
    assert {tag for window in windows for tag in window.end_cause or []} == {"limb"}
    batch = tree.evaluate_batch(ephem, [RA, 200.0], [DEC, -40.0])
    assert causes(batch[0].visibility) == causes(windows)
    assert set(batch[1].cause_value_keys) == {"limb", "keepout"}
    assert set(batch[1].constraint_values) == {
        "limb.earth_limb_angle_deg",
        "keepout.sun_angle_deg",
    }


@case
@pytest.mark.parametrize("apparent", [False, True])
def test_moving_body_carries_names(
    ephem: TLEEphemeris, case: str, apparent: bool
) -> None:
    named, plain, names = CASES[case]
    ras = np.linspace(0.0, 90.0, N_ROWS).tolist()
    decs = np.linspace(-30.0, 30.0, N_ROWS).tolist()
    result = named.evaluate_moving_body(
        ephem, target_ras=ras, target_decs=decs, apparent=apparent
    )
    expected = plain.evaluate_moving_body(
        ephem, target_ras=ras, target_decs=decs, apparent=apparent
    )
    assert result.constraint_array == expected.constraint_array
    assert sorted_causes(result.visibility) == renamed(expected.visibility, names)
    assert_values_renamed(
        result.cause_value_keys,
        result.constraint_values,
        expected.cause_value_keys,
        expected.constraint_values,
        names,
    )


@case
@pytest.mark.parametrize("target_rolls", [None, [30.0] * 40])
def test_elementwise_carries_names(
    ephem: TLEEphemeris, case: str, target_rolls: list[float] | None
) -> None:
    named, plain, names = CASES[case]
    rng = np.random.default_rng(5)
    ras = rng.uniform(0.0, 360.0, 40)
    decs = rng.uniform(-60.0, 60.0, 40)
    times = [BEGIN + timedelta(minutes=int(i)) for i in rng.integers(0, N_ROWS, 40)]
    result = named.evaluate_elementwise(
        ephem, ras, decs, times=times, target_rolls=target_rolls, n_roll_samples=12
    )
    expected = plain.evaluate_elementwise(
        ephem, ras, decs, times=times, target_rolls=target_rolls, n_roll_samples=12
    )
    order = [names.get(tag, tag) for tag in expected.component_order]
    assert result.component_order == order
    assert set(result.component_violated) == set(order)
    for tag, reported in zip(expected.component_order, order, strict=True):
        np.testing.assert_array_equal(
            result.component_violated[reported], expected.component_violated[tag]
        )
    flags = [result.component_violated[tag] & result.constraint_array for tag in order]
    np.testing.assert_array_equal(
        result.first_violated, np.select(flags, order, default="")
    )
    assert_values_renamed(
        result.cause_value_keys,
        result.constraint_values,
        expected.cause_value_keys,
        expected.constraint_values,
        names,
    )


@case
@pytest.mark.parametrize("apparent", [False, True])
@pytest.mark.parametrize("target_rolls", [None, [0.0, 30.0, None]])
def test_grid_carries_names(
    ephem: TLEEphemeris,
    case: str,
    apparent: bool,
    target_rolls: list[float | None] | None,
) -> None:
    named, plain, names = CASES[case]
    ras, decs = [RA, 200.0, 310.0], [DEC, -40.0, 5.0]
    result = named.evaluate_grid(
        ephem,
        ras,
        decs,
        target_rolls=target_rolls,
        n_roll_samples=12,
        apparent=apparent,
    )
    expected = plain.evaluate_grid(
        ephem,
        ras,
        decs,
        target_rolls=target_rolls,
        n_roll_samples=12,
        apparent=apparent,
    )
    order = [names.get(tag, tag) for tag in expected.component_order]
    assert result.component_order == order
    assert set(result.component_violated) == set(order)
    for tag, reported in zip(expected.component_order, order, strict=True):
        np.testing.assert_array_equal(
            result.component_violated[reported], expected.component_violated[tag]
        )
    flags = [result.component_violated[tag] & result.constraint_array for tag in order]
    np.testing.assert_array_equal(
        result.first_violated, np.select(flags, order, default="")
    )
    assert_values_renamed(
        result.cause_value_keys,
        result.constraint_values,
        expected.cause_value_keys,
        expected.constraint_values,
        names,
    )


@pytest.mark.parametrize("case", ["named_offset", "inside_offset"])
def test_roll_sweep_carries_names(ephem: TLEEphemeris, case: str) -> None:
    """With the roll free, causes are those at each sample's witness roll."""
    named, plain, names = CASES[case]
    ras, decs = [RA, 200.0, 310.0], [DEC, -40.0, 5.0]
    results = named.evaluate_batch(ephem, ras, decs, n_roll_samples=12)
    expected = plain.evaluate_batch(ephem, ras, decs, n_roll_samples=12)
    assert any(len(result.visibility) > 1 for result in results)
    for result, plain_result in zip(results, expected, strict=True):
        assert result.constraint_array == plain_result.constraint_array
        assert sorted_causes(result.visibility) == renamed(
            plain_result.visibility, names
        )
    single = named.evaluate(ephem, RA, DEC, n_roll_samples=12)
    assert causes(single.visibility) == causes(results[0].visibility)


# The tags of unnamed trees, as they were before constraints could be named.
UNNAMED: list[tuple[ConstraintConfig, list[str], dict[str, list[str]]]] = [
    (sun(), ["sun"], {"sun": ["sun_angle_deg"]}),
    (
        sun() & sun(100.0) & moon(),
        ["sun", "sun_2", "moon"],
        {
            "sun": ["sun.sun_angle_deg"],
            "sun_2": ["sun_2.sun_angle_deg"],
            "moon": ["moon.moon_angle_deg"],
        },
    ),
    (
        sun() & (sun(50.0) | sun(60.0)) & moon(),
        ["sun", "sun_2", "sun_2_2", "moon"],
        {
            "sun": ["sun.sun_angle_deg"],
            "sun_2": ["or.sun.sun_angle_deg"],
            "sun_2_2": ["or.sun_2.sun_angle_deg"],
            "moon": ["moon.moon_angle_deg"],
        },
    ),
    (
        sun() & sun(46.0) & (sun(50.0) | sun(60.0)),
        ["sun", "sun_2", "sun_3", "sun_2_2"],
        {
            "sun": ["sun.sun_angle_deg"],
            "sun_2": ["sun_2.sun_angle_deg"],
            "sun_3": ["or.sun.sun_angle_deg"],
            "sun_2_2": ["or.sun_2.sun_angle_deg"],
        },
    ),
    (~sun(), ["not.sun"], {"not.sun": ["sun_angle_deg"]}),
    (
        sun() & ~sun(50.0) & ~(moon() | sun(70.0)),
        ["sun", "not.sun", "not.moon", "not.sun_2"],
        {
            "sun": ["sun.sun_angle_deg"],
            "not.sun": ["not.sun_angle_deg"],
            "not.moon": ["not_2.moon.moon_angle_deg"],
            "not.sun_2": ["not_2.sun.sun_angle_deg"],
        },
    ),
    (offset(sun()), ["sun"], {"sun": ["sun_angle_deg"]}),
    (
        offset(sun() & moon()) & sun(100.0),
        ["sun", "moon", "sun_2"],
        {
            "sun": ["boresight_offset.sun.sun_angle_deg"],
            "moon": ["boresight_offset.moon.moon_angle_deg"],
            "sun_2": ["sun.sun_angle_deg"],
        },
    ),
    (
        saa() & sun() & saa() & (saa() | sun(50.0)),
        ["saa", "sun", "saa_2", "saa_3", "sun_2"],
        {
            "saa": [],
            "sun": ["sun.sun_angle_deg"],
            "saa_2": [],
            "saa_3": [],
            "sun_2": ["or.sun.sun_angle_deg"],
        },
    ),
    (
        sun() ^ (moon() & sun(60.0)),
        ["sun", "moon", "sun_2"],
        {
            "sun": ["sun.sun_angle_deg"],
            "moon": ["and.moon.moon_angle_deg"],
            "sun_2": ["and.sun.sun_angle_deg"],
        },
    ),
    (
        AtLeastConstraint(min_violated=2, constraints=[sun(), sun(50.0), ~moon()]),
        ["sun", "sun_2", "not.moon"],
        {
            "sun": ["sun.sun_angle_deg"],
            "sun_2": ["sun_2.sun_angle_deg"],
            "not.moon": ["not.moon_angle_deg"],
        },
    ),
    (
        ~offset(sun()) & offset(~sun(50.0)),
        ["not.sun", "not.sun_2"],
        {
            "not.sun": ["not.sun_angle_deg"],
            "not.sun_2": ["boresight_offset.sun_angle_deg"],
        },
    ),
]


@pytest.mark.parametrize("index", range(len(UNNAMED)))
def test_unnamed_trees_keep_their_tags(ephem: TLEEphemeris, index: int) -> None:
    tree, order, value_keys = UNNAMED[index]
    assert "name" not in tree.model_dump_json()
    result = tree.evaluate(ephem, RA, DEC, n_roll_samples=12)
    assert result.cause_value_keys == value_keys
    assert sorted(result.constraint_values) == sorted(
        key for keys in value_keys.values() for key in keys
    )
    grid = tree.evaluate_grid(ephem, [RA], [DEC], n_roll_samples=12)
    assert grid.component_order == order
    assert grid.cause_value_keys == value_keys
    times = [BEGIN, BEGIN + timedelta(minutes=7)]
    rows = tree.evaluate_elementwise(ephem, [RA, RA], [DEC, DEC], times=times)
    assert rows.component_order == order
    assert rows.cause_value_keys == value_keys
    # Written to TOML and read back, the tree still reports the same tags.
    restored = parse_constraint_toml(tree.to_toml())
    assert "name" not in restored.model_dump_json()
    assert restored.evaluate_grid(ephem, [RA], [DEC]).component_order == order


@case
def test_json_round_trip_keeps_names(ephem: TLEEphemeris, case: str) -> None:
    named, _, _ = CASES[case]
    order = named.evaluate_grid(ephem, [RA], [DEC]).component_order
    restored = CombinedConstraintConfig.validate_json(named.model_dump_json())
    assert restored == named
    assert CombinedConstraintConfig.validate_python(named.model_dump()) == named
    assert restored.evaluate_grid(ephem, [RA], [DEC]).component_order == order
    native = Constraint.from_json(named.model_dump_json())
    assert Constraint.from_json(native.to_json()).to_dict() == native.to_dict()
    assert native.evaluate_grid(ephem, [RA], [DEC]).component_order == order
    assert native.with_status("preferred").to_dict() == {
        **native.to_dict(),
        "status": "preferred",
    }


def test_name_is_serialized_only_when_given() -> None:
    assert sun().model_dump() == {
        "status": "required",
        "type": "sun",
        "min_angle": 45.0,
        "max_angle": None,
    }
    assert sun(name="keepout").model_dump()["name"] == "keepout"
    assert sun(name="keepout").as_preferred().name == "keepout"


@case
def test_toml_round_trip_keeps_names(ephem: TLEEphemeris, case: str) -> None:
    named, _, _ = CASES[case]
    if case == "named_negation":
        with pytest.raises(ValueError, match="name 'shadow' on a 'not'"):
            named.to_toml()
        return
    order = named.evaluate_grid(ephem, [RA], [DEC]).component_order
    restored = parse_constraint_toml(named.to_toml())
    assert restored.evaluate_grid(ephem, [RA], [DEC]).component_order == order


def test_toml_definitions_take_the_names() -> None:
    text = (sun(name="keepout") & sun(100.0) & ~moon(name="sun")).to_toml()
    assert 'expression = "keepout & sun_2 & ~sun"' in text
    assert "[definitions.keepout]" in text
    assert 'name = "keepout"' in text
    # The unnamed constraint's table is numbered past the name another took.
    assert "[definitions.sun_2]" in text
    first, second, third = parse_constraint_toml(text).model_dump()["constraints"]
    assert first["name"] == "keepout" and "name" not in second
    assert "name" not in third and third["constraint"]["name"] == "sun"


HAND_WRITTEN = """
expression = "anti_sun & sun_2 & telescope & (earth | earth)"

[definitions.anti_sun]
type = "sun"
min_angle = 45.0

[definitions.sun_2]
type = "sun"
min_angle = 100.0

[definitions.telescope]
type = "boresight_offset"
pitch_deg = 20.0
constraint_expression = "finder"

[definitions.finder]
type = "moon"
min_angle = 30.0

[definitions.earth]
type = "earth_limb"
min_angle = 15.0
name = "limb"
"""


def test_toml_tables_name_their_constraints(ephem: TLEEphemeris) -> None:
    tree = parse_constraint_toml(HAND_WRITTEN)
    anti_sun, sun_2, telescope, either = tree.model_dump()["constraints"]
    assert anti_sun["name"] == "anti_sun"
    # The name the writer generates for an unnamed constraint names nothing.
    assert "name" not in sun_2
    # An offset is named only by a name key; the table it wraps is named.
    assert "name" not in telescope and telescope["constraint"]["name"] == "finder"
    # A name key is kept even where it cannot be reported.
    assert [child["name"] for child in either["constraints"]] == ["limb", "limb"]
    with pytest.raises(ValueError, match="'limb' is used more than once"):
        tree.evaluate(ephem, RA, DEC)

    once = parse_constraint_toml(HAND_WRITTEN.replace("(earth | earth)", "earth"))
    order = once.evaluate_grid(ephem, [RA], [DEC]).component_order
    assert order == ["anti_sun", "sun_2", "finder", "limb"]


def test_toml_table_used_twice_stays_unnamed(ephem: TLEEphemeris) -> None:
    text = HAND_WRITTEN.replace("anti_sun & sun_2", "anti_sun & ~anti_sun").replace(
        'name = "limb"', ""
    )
    tree = parse_constraint_toml(text)
    assert "name" not in tree.model_dump_json().replace('"name":"finder"', "")
    order = tree.evaluate_grid(ephem, [RA], [DEC]).component_order
    assert order == ["sun", "not.sun", "finder", "earth_limb", "earth_limb_2"]


@pytest.mark.parametrize("name", ["", "2nd", "not.sun", "anti-sun", "anti sun", "é"])
def test_invalid_names_are_rejected(name: str) -> None:
    with pytest.raises(ValidationError):
        sun(name=name)
    with pytest.raises(ValueError, match="Invalid constraint name"):
        Constraint.from_json(json.dumps({**sun().model_dump(), "name": name}))


def test_combinators_cannot_be_named() -> None:
    with pytest.raises(ValidationError, match="Cannot name the 'and' combinator"):
        AndConstraint(constraints=[sun(), moon()], name="both")
    for kind in ["and", "or", "xor", "at_least"]:
        config = {
            "type": kind,
            "name": "both",
            "min_violated": 1,
            "constraints": [sun().model_dump(), moon().model_dump()],
        }
        with pytest.raises(ValidationError, match="Cannot name"):
            CombinedConstraintConfig.validate_python(config)
        with pytest.raises(ValueError, match=f"Cannot name the '{kind}' combinator"):
            Constraint.from_json(json.dumps(config))


@pytest.mark.parametrize(
    ("tree", "message"),
    [
        (sun(name="keepout") & moon(name="keepout"), "'keepout' is used more than"),
        (sun(name="a") & ~sun(100.0, name="a"), "'a' is used more than once"),
        (sun(name="sun_2") & sun(100.0), "'sun_2' is also the tag of an unnamed"),
        (moon(name="sun") | sun(), "'sun' is also the tag of an unnamed"),
        (offset(sun(name="inner"), name="outer"), "Cannot name the 'boresight_offset'"),
        (offset(sun() & moon(), name="outer"), "must wrap exactly one constraint"),
        (negated(sun() | moon(), name="outer"), "Cannot name the 'not' constraint"),
        (negated(negated(sun(), name="inner"), name="outer"), "Cannot name the 'not'"),
        # The values of 'sun_2' would take the key of the unnamed Sun after it.
        (
            (sun(name="a") | sun(50.0, name="b"))
            & sun(60.0, name="sun_2")
            & sun(70.0)
            & sun(80.0),
            "gives its values the key of another",
        ),
    ],
)
def test_names_that_cannot_be_reported_are_rejected(
    ephem: TLEEphemeris, tree: ConstraintConfig, message: str
) -> None:
    evaluations: list[Callable[[], object]] = [
        lambda: tree.evaluate(ephem, RA, DEC),
        lambda: tree.evaluate_grid(ephem, [RA], [DEC]),
        lambda: tree.evaluate_elementwise(ephem, [RA], [DEC], times=[BEGIN]),
        lambda: tree.evaluate_moving_body(
            ephem, target_ras=[RA] * N_ROWS, target_decs=[DEC] * N_ROWS
        ),
    ]
    for evaluate in evaluations:
        with pytest.raises(ValueError, match=message):
            evaluate()


def test_toml_repeated_wrapper_does_not_name_its_child(ephem: TLEEphemeris) -> None:
    text = HAND_WRITTEN.replace(
        "anti_sun & sun_2 & telescope & (earth | earth)", "telescope & ~telescope"
    )
    tree = parse_constraint_toml(text)
    assert "finder" not in tree.model_dump_json()
    assert tree.evaluate_grid(ephem, [RA], [DEC]).component_order == [
        "moon",
        "not.moon",
    ]


def test_toml_unused_wrapper_does_not_count_as_a_use(ephem: TLEEphemeris) -> None:
    text = HAND_WRITTEN.replace(
        "anti_sun & sun_2 & telescope & (earth | earth)", "finder"
    )
    tree = parse_constraint_toml(text)
    assert tree.evaluate_grid(ephem, [RA], [DEC]).component_order == ["finder"]


def test_escaped_name_key_is_reported(ephem: TLEEphemeris) -> None:
    tree = Constraint.from_json(
        r'{"type":"sun","min_angle":45.0,"n\u0061me":"keepout"}'
    )
    assert tree.evaluate_grid(ephem, [RA], [DEC]).component_order == ["keepout"]
