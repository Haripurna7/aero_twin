
import pytest
import torch
import torch.nn as nn

from src.physics.heat_equation import HeatEquation
from src.training.losses import (
    pde_loss,
    initial_condition_loss,
    boundary_condition_loss,
    compute_total_loss,
)


class ZeroModel(nn.Module):
    def forward(self, points):
        return points[:, 0:1] * 0.0


class AnalyticalModel(nn.Module):
    def forward(self, points):
        x = points[:, 0:1]
        y = points[:, 1:2]
        z = points[:, 2:3]

        return (
            torch.sin(torch.pi * x)
            * torch.sin(torch.pi * y)
            * torch.sin(torch.pi * z)
        )


def make_physics():
    return HeatEquation(
        rho=1.0,
        cp=1.0,
        k=1.0,
        length_scale=1.0,
        time_scale=1.0,
        temperature_scale=1.0,
    )


def test_initial_condition_loss_is_zero_for_matching_model():
    model = AnalyticalModel()

    points = torch.rand(32, 4)
    points[:, 3] = 0.0

    loss = initial_condition_loss(model, points)

    assert loss.item() < 1e-6


def test_boundary_condition_loss_is_zero_for_zero_model():
    model = ZeroModel()

    points = torch.rand(30, 4)
    points[:10, 0] = 0.0
    points[10:20, 1] = 1.0
    points[20:, 2] = 0.0

    loss = boundary_condition_loss(model, points)

    assert loss.item() == 0.0


def test_boundary_loss_rejects_interior_points():
    model = ZeroModel()
    points = torch.full((10, 4), 0.5)

    with pytest.raises(ValueError):
        boundary_condition_loss(model, points)


def test_initial_loss_rejects_nonzero_time():
    model = ZeroModel()
    points = torch.rand(10, 4)
    points[:, 3] = 0.5

    with pytest.raises(ValueError):
        initial_condition_loss(model, points)


def test_pde_loss_is_zero_for_zero_model():
    model = ZeroModel()
    physics = make_physics()
    points = torch.rand(20, 4)

    loss = pde_loss(model, physics, points)

    assert loss.item() == 0.0


def test_total_loss_supports_backpropagation():
    model = nn.Sequential(
        nn.Linear(4, 16),
        nn.Tanh(),
        nn.Linear(16, 1),
    )

    physics = make_physics()

    pde_points = torch.rand(12, 4)

    initial_points = torch.rand(12, 4)
    initial_points[:, 3] = 0.0

    boundary_points = torch.rand(12, 4)
    boundary_points[:, 0] = 0.0

    losses = compute_total_loss(
        model,
        physics,
        pde_points,
        initial_points,
        boundary_points,
    )

    losses["total"].backward()

    assert losses["total"].item() >= 0

    for parameter in model.parameters():
        assert parameter.grad is not None


def test_negative_loss_weight_is_rejected():
    model = ZeroModel()
    physics = make_physics()
    points = torch.rand(10, 4)

    with pytest.raises(ValueError):
        compute_total_loss(
            model,
            physics,
            points,
            points.clone().index_fill(1, torch.tensor([3]), 0.0),
            points.clone().index_fill(1, torch.tensor([0]), 0.0),
            lambda_pde=-1.0,
        )


@pytest.mark.parametrize(
    "weight,error",
    [
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        ("1", TypeError),
        (True, TypeError),
    ],
)
def test_non_finite_or_non_numeric_loss_weights_are_rejected(weight, error):
    model = ZeroModel()
    physics = make_physics()
    points = torch.rand(10, 4)
    initial = points.clone()
    initial[:, 3] = 0.0
    boundary = points.clone()
    boundary[:, 0] = 0.0

    with pytest.raises(error):
        compute_total_loss(
            model,
            physics,
            points,
            initial,
            boundary,
            lambda_pde=weight,
        )
