
import math

import pytest
import torch

from src.data.analytical_solution import (
    analytical_solution,
    physical_temperature,
)


DIFFUSION = 0.0030232183166720413


def test_initial_condition_matches_expected_temperature():
    points = torch.tensor(
        [[0.5, 0.5, 0.5, 0.0]],
        dtype=torch.float64,
    )

    result = analytical_solution(points, DIFFUSION)

    torch.testing.assert_close(
        result,
        torch.ones((1, 1), dtype=torch.float64),
    )


def test_boundary_temperature_is_zero():
    points = torch.tensor(
        [
            [0.0, 0.5, 0.5, 0.2],
            [1.0, 0.5, 0.5, 0.2],
            [0.5, 0.0, 0.5, 0.2],
            [0.5, 0.5, 1.0, 0.2],
        ],
        dtype=torch.float64,
    )

    result = analytical_solution(points, DIFFUSION)

    torch.testing.assert_close(
        result,
        torch.zeros((4, 1), dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )


def test_temperature_decreases_with_time():
    points = torch.tensor(
        [
            [0.5, 0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5, 1.0],
        ],
        dtype=torch.float64,
    )

    result = analytical_solution(points, DIFFUSION)

    assert result[0] > result[1] > result[2]


def test_physical_temperature_conversion():
    points = torch.tensor(
        [[0.5, 0.5, 0.5, 0.0]],
        dtype=torch.float64,
    )

    result = physical_temperature(points, DIFFUSION)

    torch.testing.assert_close(
        result,
        torch.tensor([[400.0]], dtype=torch.float64),
    )


def test_invalid_point_shape_is_rejected():
    points = torch.rand(10, 3)

    with pytest.raises(ValueError):
        analytical_solution(points, DIFFUSION)


def test_invalid_diffusion_is_rejected():
    points = torch.rand(10, 4)

    with pytest.raises(ValueError):
        analytical_solution(points, 0.0)


@pytest.mark.parametrize(
    "value,error",
    [
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (True, TypeError),
        ("bad", TypeError),
    ],
)
def test_analytical_solution_rejects_invalid_diffusion(value, error):
    with pytest.raises(error):
        analytical_solution(torch.rand(2, 4), value)


def test_analytical_solution_rejects_non_finite_or_out_of_domain_points():
    points = torch.rand(2, 4)
    points[0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        analytical_solution(points, DIFFUSION)

    points = torch.rand(2, 4)
    points[0, 0] = -0.1
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        analytical_solution(points, DIFFUSION)


@pytest.mark.parametrize(
    "reference,scale",
    [
        (float("nan"), 100.0),
        (300.0, float("inf")),
        (300.0, 0.0),
    ],
)
def test_physical_temperature_rejects_invalid_scalars(reference, scale):
    with pytest.raises((TypeError, ValueError)):
        physical_temperature(
            torch.rand(2, 4),
            DIFFUSION,
            reference_temperature=reference,
            temperature_scale=scale,
        )
