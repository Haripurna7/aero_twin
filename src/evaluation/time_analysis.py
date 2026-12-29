import math

import torch

from src.data.analytical_solution import analytical_solution
from src.evaluation.metrics import calculate_metrics


def evaluate_time_slices(
    model,
    diffusion,
    time_points,
    n_spatial_samples=5000,
    seed=2026,
    device=None,
):
    """
    Evaluate a PINN independently at selected normalized time points.

    The same spatial coordinates are reused at every time point so
    differences in metrics reflect temporal changes rather than changes
    in the sampled spatial locations.
    """

    if not callable(model):
        raise TypeError("model must be callable")

    if not isinstance(time_points, (list, tuple)) or not time_points:
        raise ValueError("time_points must be a non-empty list or tuple")

    validated_times = []

    for value in time_points:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("Every time point must be numeric")

        if not math.isfinite(value):
            raise ValueError("Time points must be finite")

        if not 0.0 <= value <= 1.0:
            raise ValueError("Time points must be within [0, 1]")

        validated_times.append(float(value))

    if len(set(validated_times)) != len(validated_times):
        raise ValueError("Time points must be unique")

    if (
        isinstance(n_spatial_samples, bool)
        or not isinstance(n_spatial_samples, int)
        or n_spatial_samples <= 0
    ):
        raise ValueError("n_spatial_samples must be a positive integer")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    if device is None:
        try:
            device = next(model.parameters()).device
        except (StopIteration, AttributeError):
            device = torch.device("cpu")
    else:
        device = torch.device(device)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    spatial_points = torch.rand(
        n_spatial_samples,
        3,
        generator=generator,
        dtype=torch.float32,
    )

    previous_training_state = getattr(model, "training", None)

    if hasattr(model, "eval"):
        model.eval()

    results = []

    try:
        with torch.no_grad():
            for tau in validated_times:
                time_column = torch.full(
                    (n_spatial_samples, 1),
                    tau,
                    dtype=spatial_points.dtype,
                )

                points = torch.cat(
                    [spatial_points, time_column],
                    dim=1,
                ).to(device)

                targets = analytical_solution(
                    points,
                    diffusion,
                )

                predictions = model(points)

                metrics = calculate_metrics(
                    predictions,
                    targets,
                )

                results.append(
                    {
                        "time": tau,
                        "sample_count": n_spatial_samples,
                        **metrics,
                    }
                )
    finally:
        if previous_training_state is not None and hasattr(model, "train"):
            model.train(previous_training_state)

    return {
        "evaluation_reference": "Analytical heat-equation solution",
        "random_seed": seed,
        "spatial_sample_count": n_spatial_samples,
        "spatial_sampling": "Uniform random coordinates reused at every time",
        "time_slices": results,
    }