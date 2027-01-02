
import math
import numbers
from pathlib import Path

import torch

from src.data.analytical_solution import analytical_solution
from src.io_utils import save_torch_exclusive


def generate_analytical_dataset(
    n_samples=10000,
    diffusion=0.0030232183166720413,
    seed=42,
    dtype=torch.float32,
):
    """
    Generate synthetic space-time-temperature data
    using the analytical heat equation solution.

    Returns:
        points: Tensor of shape (n_samples, 4)
        temperatures: Tensor of shape (n_samples, 1)
    """

    if isinstance(n_samples, bool) or not isinstance(n_samples, int):
        raise TypeError("n_samples must be an integer.")

    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer.")
    if seed < 0:
        raise ValueError("seed must be non-negative.")

    if isinstance(diffusion, bool) or not isinstance(diffusion, numbers.Real):
        raise TypeError("diffusion must be numeric.")

    if not math.isfinite(diffusion) or diffusion <= 0:
        raise ValueError("diffusion must be positive and finite.")

    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise TypeError("dtype must be a floating-point torch dtype.")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    points = torch.rand(
        (n_samples, 4),
        generator=generator,
        dtype=dtype,
    )

    temperatures = analytical_solution(points, diffusion)

    return points, temperatures


def save_dataset(points, temperatures, output_path):
    """
    Save generated thermal data in PyTorch format.
    """

    validate_dataset(points, temperatures)

    output_path = Path(output_path)
    return save_torch_exclusive(
        {
            "points": points.detach().cpu(),
            "temperatures": temperatures.detach().cpu(),
        },
        output_path,
    )


def load_dataset(input_path, map_location="cpu"):
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    dataset = torch.load(
        input_path,
        map_location=map_location,
        weights_only=True,
    )
    if not isinstance(dataset, dict):
        raise ValueError("Dataset file must contain a dictionary.")
    if set(dataset) != {"points", "temperatures"}:
        raise ValueError(
            "Dataset file must contain exactly 'points' and 'temperatures'."
        )

    points = dataset["points"]
    temperatures = dataset["temperatures"]
    validate_dataset(points, temperatures)
    return points, temperatures


def validate_dataset(points, temperatures):
    if not isinstance(points, torch.Tensor):
        raise TypeError("points must be a PyTorch tensor.")
    if not isinstance(temperatures, torch.Tensor):
        raise TypeError("temperatures must be a PyTorch tensor.")
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("points must have shape (N, 4).")
    if temperatures.shape != (points.shape[0], 1):
        raise ValueError("temperatures must have shape (N, 1).")
    if points.shape[0] == 0:
        raise ValueError("Dataset cannot be empty.")
    if not points.is_floating_point() or not temperatures.is_floating_point():
        raise TypeError("Dataset tensors must have floating-point dtypes.")
    if points.device != temperatures.device:
        raise ValueError("points and temperatures must be on the same device.")
    if not torch.isfinite(points).all():
        raise ValueError("points contain non-finite values.")
    if not torch.isfinite(temperatures).all():
        raise ValueError("temperatures contain non-finite values.")
    if not torch.all((points >= 0.0) & (points <= 1.0)):
        raise ValueError("All input coordinates must lie in [0, 1].")
    if not torch.all((temperatures >= 0.0) & (temperatures <= 1.0)):
        raise ValueError("Normalized temperatures must lie in [0, 1].")


def validate_thermal_dataset(
    points,
    temperatures,
    diffusion,
    tolerance=1e-5,
):
    """Validate dimensions, ranges, analytical targets, and cube boundaries."""
    validate_dataset(points, temperatures)

    if (
        isinstance(diffusion, bool)
        or not isinstance(diffusion, numbers.Real)
        or not math.isfinite(diffusion)
        or diffusion <= 0
    ):
        raise ValueError("diffusion must be positive and finite.")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, numbers.Real)
        or not math.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("tolerance must be positive and finite.")

    expected = analytical_solution(points, diffusion)
    if not torch.allclose(
        temperatures,
        expected,
        rtol=tolerance,
        atol=tolerance,
    ):
        max_error = torch.max(torch.abs(temperatures - expected)).item()
        raise ValueError(
            f"Dataset temperatures disagree with the analytical solution "
            f"(maximum error: {max_error:.3e})."
        )

    boundary_mask = torch.any(
        torch.isclose(points[:, :3], torch.zeros_like(points[:, :3]), atol=tolerance)
        | torch.isclose(points[:, :3], torch.ones_like(points[:, :3]), atol=tolerance),
        dim=1,
    )
    if torch.any(boundary_mask):
        boundary_values = temperatures[boundary_mask]
        if not torch.allclose(
            boundary_values,
            torch.zeros_like(boundary_values),
            rtol=0.0,
            atol=tolerance,
        ):
            raise ValueError(
                "Boundary temperatures must equal the normalized reference value."
            )

    return {
        "sample_count": points.shape[0],
        "finite": True,
        "analytical_max_error": torch.max(
            torch.abs(temperatures - expected)
        ).item(),
    }
