
import math
from pathlib import Path

import torch

from src.data.analytical_solution import analytical_solution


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

    if not isinstance(diffusion, (int, float)):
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

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "points": points.detach().cpu(),
            "temperatures": temperatures.detach().cpu(),
        },
        output_path,
    )

    return output_path
