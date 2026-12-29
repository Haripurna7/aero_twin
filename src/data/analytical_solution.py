
import math
import numbers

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

    if not torch.isfinite(points).all():
        raise ValueError("Points contain non-finite values.")

    if not torch.all((points >= 0.0) & (points <= 1.0)):
        raise ValueError("All input coordinates must lie in [0, 1].")


def _validate_positive_scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a numeric scalar.")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")

def analytical_solution(points, diffusion):
    """
    Calculate the exact dimensionless temperature solution
    for the current 3D transient heat conduction benchmark.

    u(X,Y,Z,tau) =
        sin(pi*X) * sin(pi*Y) * sin(pi*Z)
        * exp(-3*pi^2*D*tau)
    """
    _validate_points(points)

    _validate_positive_scalar(diffusion, "Diffusion")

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
    if (
        isinstance(reference_temperature, bool)
        or not isinstance(reference_temperature, numbers.Real)
        or not math.isfinite(reference_temperature)
    ):
        raise ValueError("Reference temperature must be a finite numeric scalar.")

    _validate_positive_scalar(temperature_scale, "Temperature scale")

    normalized = analytical_solution(points, diffusion)

    return reference_temperature + temperature_scale * normalized
