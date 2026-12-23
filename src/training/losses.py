
import torch


def _validate_points(points):
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(
            "Expected points with shape (batch_size, 4): X, Y, Z, tau."
        )

    if points.shape[0] == 0:
        raise ValueError("Point batch cannot be empty.")


def pde_loss(model, physics, points):
    """
    Penalize violations of the dimensionless heat equation.
    """
    _validate_points(points)

    residual = physics.residual(model, points)
    return torch.mean(residual ** 2)


def initial_condition_loss(model, points):
    """
    Enforce u(X,Y,Z,0) = sin(pi X) sin(pi Y) sin(pi Z).

    Points must have normalized time tau = 0.
    """
    _validate_points(points)

    if not torch.allclose(
        points[:, 3:4],
        torch.zeros_like(points[:, 3:4]),
        atol=1e-6,
    ):
        raise ValueError("Initial-condition points must have tau = 0.")

    x = points[:, 0:1]
    y = points[:, 1:2]
    z = points[:, 2:3]

    target = (
        torch.sin(torch.pi * x)
        * torch.sin(torch.pi * y)
        * torch.sin(torch.pi * z)
    )

    prediction = model(points)

    return torch.mean((prediction - target) ** 2)


def boundary_condition_loss(model, points):
    """
    Enforce normalized temperature u = 0 on spatial boundaries.

    Points must lie on at least one of the six cube faces.
    """
    _validate_points(points)

    xyz = points[:, :3]

    on_boundary = torch.isclose(
        xyz,
        torch.zeros_like(xyz),
        atol=1e-6,
    ) | torch.isclose(
        xyz,
        torch.ones_like(xyz),
        atol=1e-6,
    )

    valid_points = torch.any(on_boundary, dim=1)

    if not torch.all(valid_points):
        raise ValueError(
            "All boundary points must lie on a cube face."
        )

    prediction = model(points)

    return torch.mean(prediction ** 2)


def compute_total_loss(
    model,
    physics,
    pde_points,
    initial_points,
    boundary_points,
    lambda_pde=1.0,
    lambda_ic=1.0,
    lambda_bc=1.0,
):
    """
    Calculate all PINN loss components and their weighted total.
    """
    weights = (lambda_pde, lambda_ic, lambda_bc)

    if any(weight < 0 for weight in weights):
        raise ValueError("Loss weights cannot be negative.")

    if not any(weight > 0 for weight in weights):
        raise ValueError("At least one loss weight must be positive.")

    loss_pde = pde_loss(model, physics, pde_points)
    loss_ic = initial_condition_loss(model, initial_points)
    loss_bc = boundary_condition_loss(model, boundary_points)

    total = (
        lambda_pde * loss_pde
        + lambda_ic * loss_ic
        + lambda_bc * loss_bc
    )

    return {
        "total": total,
        "pde": loss_pde,
        "initial": loss_ic,
        "boundary": loss_bc,
    }
