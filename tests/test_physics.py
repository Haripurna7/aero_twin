
import torch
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
