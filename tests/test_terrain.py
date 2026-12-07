"""Unit tests for terrain classification and lapse-rate correction."""

import pytest

from src.data.terrain import (
    classify_elevation,
    classify_slope,
    lapse_rate_correct,
    runoff_coefficient,
)


@pytest.mark.parametrize(
    ("deg", "expected"),
    [
        (0.0, "gentle"),
        (7.9, "gentle"),
        (8.0, "moderate"),
        (15.0, "moderate"),
        (20.0, "moderate"),
        (20.1, "steep"),
    ],
)
def test_classify_slope(deg: float, expected: str) -> None:
    assert classify_slope(deg) == expected


@pytest.mark.parametrize(
    ("elev", "expected"),
    [
        (300.0, "<500"),
        (500.0, "500-1000"),
        (1200.0, "1000-1500"),
        (1800.0, "1500-2000"),
        (2200.0, ">2000"),
    ],
)
def test_classify_elevation(elev: float, expected: str) -> None:
    assert classify_elevation(elev) == expected


def test_lapse_rate_correct() -> None:
    # Plot 1000 m higher than grid -> 6.5 C cooler
    assert lapse_rate_correct(25.0, 1000.0, 2000.0) == pytest.approx(18.5)
    # Plot 1000 m lower than grid -> 6.5 C warmer
    assert lapse_rate_correct(18.5, 2000.0, 1000.0) == pytest.approx(25.0)
    # Same elevation -> unchanged
    assert lapse_rate_correct(22.0, 1500.0, 1500.0) == pytest.approx(22.0)


def test_runoff_coefficient() -> None:
    assert (
        runoff_coefficient("gentle") < runoff_coefficient("moderate") < runoff_coefficient("steep")
    )
