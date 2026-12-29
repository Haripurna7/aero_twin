
import torch
import pytest
from src.physics.heat_equation import HeatEquation


class AnalyticalModel(torch.nn.Module):
    def forward(self, points):
        x = points[:, 0:1]
        y = points[:, 1:2]
        z = points[:, 2:3]
        t = points[:, 3:4]

        return (
            1.0
            + t
            + x**2
            + y**2
            + z**2
        )


def test_heat_equation_residual():
    model = AnalyticalModel()

    physics = HeatEquation(
        rho=1.0,
        cp=1.0,
        k=1.0,
        source=0.0,
        length_scale=1.0,
        time_scale=1.0,
        temperature_scale=1.0
    )

    points = torch.rand(20, 4)

    residual = physics.residual(model, points)

    # u_t = 1 and Laplacian(u) = 6
    assert torch.allclose(
        residual,
        torch.full_like(residual, -5.0),
        atol=1e-5
    )


@pytest.mark.parametrize(
    "parameter,value,error",
    [
        ("rho", 0.0, ValueError),
        ("cp", float("nan"), ValueError),
        ("k", -1.0, ValueError),
        ("length_scale", float("inf"), ValueError),
        ("time_scale", True, TypeError),
        ("temperature_scale", "bad", TypeError),
        ("source", float("nan"), ValueError),
    ],
)
def test_heat_equation_rejects_invalid_physical_parameters(
    parameter,
    value,
    error,
):
    with pytest.raises(error):
        HeatEquation(**{parameter: value})


def test_heat_equation_rejects_malformed_and_non_finite_points():
    physics = HeatEquation()
    model = AnalyticalModel()

    with pytest.raises(ValueError, match="shape"):
        physics.residual(model, torch.rand(4, 3))

    points = torch.rand(4, 4)
    points[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        physics.residual(model, points)


def test_heat_equation_residual_matches_analytical_solution():
    from src.data.analytical_solution import analytical_solution

    physics = HeatEquation()

    class ExactModel(torch.nn.Module):
        def forward(self, points):
            return analytical_solution(points, physics.diffusion)

    residual = physics.residual(ExactModel(), torch.rand(12, 4))

    assert torch.max(torch.abs(residual)).item() < 1e-5


def test_heat_equation_computes_derivatives_inside_no_grad_context():
    physics = HeatEquation(
        rho=1.0,
        cp=1.0,
        k=1.0,
        source=0.0,
        length_scale=1.0,
        time_scale=1.0,
        temperature_scale=1.0,
    )
    model = AnalyticalModel()
    points = torch.rand(4, 4)

    with torch.no_grad():
        residual = physics.residual(model, points)

    assert torch.allclose(residual, torch.full_like(residual, -5.0))
