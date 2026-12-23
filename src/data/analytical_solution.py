
import math

import torch


def _validate_points(points):
    if not isinstance(points, torch.Tensor):
        raise TypeError("points must be a PyTorch tensor.")

    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(
            "Expected points with shape (batch_size, 4): X, Y, Z, tau."
        )

    if points.shape[0] == 0:
        raise ValueError("Points cannot be empty.")

    if not points.is_floating_point():
        raise TypeError("Points must have a floating-point dtype.")


def analytical_solution(points, diffusion):
    """
    Calculate the exact dimensionless temperature solution
    for the current 3D transient heat conduction benchmark.

    u(X,Y,Z,tau) =
        sin(pi*X) * sin(pi*Y) * sin(pi*Z)
        * exp(-3*pi^2*D*tau)
    """
    _validate_points(points)

    if not isinstance(diffusion, (int, float)):
        raise TypeError("Diffusion must be a numeric scalar.")

    if not math.isfinite(diffusion) or diffusion <= 0:
        raise ValueError("Diffusion must be positive and finite.")

    x = points[:, 0:1]
    y = points[:, 1:2]
    z = points[:, 2:3]
    tau = points[:, 3:4]

    spatial_term = (
        torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    )

    temporal_term = torch.exp(
        -3.0 * (torch.pi ** 2) * diffusion * tau
    )

    return spatial_term * temporal_term


def physical_temperature(
    points,
    diffusion,
    reference_temperature=300.0,
    temperature_scale=100.0,
):
    """
    Convert normalized temperature into physical temperature:

    T = T_reference + temperature_scale * u
    """
    if not math.isfinite(reference_temperature):
        raise ValueError("Reference temperature must be finite.")

    if not math.isfinite(temperature_scale) or temperature_scale <= 0:
        raise ValueError("Temperature scale must be positive and finite.")

    normalized = analytical_solution(points, diffusion)

    return reference_temperature + temperature_scale * normalized
