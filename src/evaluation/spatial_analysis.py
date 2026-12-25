
import math

import torch

from src.data.analytical_solution import analytical_solution
from src.evaluation.metrics import calculate_metrics


def evaluate_spatial_regions(
    model,
    diffusion,
    time_points,
    regions_per_axis=3,
    samples_per_region=256,
    seed=2026,
    device=None,
):
    """
    Evaluate prediction errors across equally sized 3D spatial regions.

    The same spatial coordinates are reused at every requested time.
    Each region is sampled uniformly within its own spatial bounds.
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

    for name, value in [
        ("regions_per_axis", regions_per_axis),
        ("samples_per_region", samples_per_region),
        ("seed", seed),
    ]:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")

    if regions_per_axis <= 0:
        raise ValueError("regions_per_axis must be positive")

    if samples_per_region <= 0:
        raise ValueError("samples_per_region must be positive")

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

    region_samples = []
    region_metadata = []

    width = 1.0 / regions_per_axis

    for i in range(regions_per_axis):
        for j in range(regions_per_axis):
            for k in range(regions_per_axis):
                lower = torch.tensor(
                    [i * width, j * width, k * width],
                    dtype=torch.float32,
                )

                upper = lower + width

                random_values = torch.rand(
                    samples_per_region,
                    3,
                    generator=generator,
                    dtype=torch.float32,
                )

                spatial_points = lower + random_values * width

                region_samples.append(spatial_points)

                region_metadata.append(
                    {
                        "region_id": f"x{i}_y{j}_z{k}",
                        "grid_index": [i, j, k],
                        "lower_bounds": lower.tolist(),
                        "upper_bounds": upper.tolist(),
                        "sample_count": samples_per_region,
                    }
                )

    previous_training_state = getattr(model, "training", None)

    if hasattr(model, "eval"):
        model.eval()

    time_results = []

    try:
        with torch.no_grad():
            for tau in validated_times:
                region_results = []

                for metadata, spatial_points in zip(
                    region_metadata,
                    region_samples,
                ):
                    time_column = torch.full(
                        (samples_per_region, 1),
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

                    region_results.append(
                        {
                            **metadata,
                            **metrics,
                        }
                    )

                time_results.append(
                    {
                        "time": tau,
                        "regions": region_results,
                    }
                )
    finally:
        if previous_training_state is not None and hasattr(model, "train"):
            model.train(previous_training_state)

    return {
        "evaluation_reference": "Analytical heat-equation solution",
        "random_seed": seed,
        "regions_per_axis": regions_per_axis,
        "total_regions": regions_per_axis ** 3,
        "samples_per_region": samples_per_region,
        "total_samples_per_time": (
            regions_per_axis ** 3 * samples_per_region
        ),
        "spatial_sampling": (
            "Uniform random coordinates sampled independently "
            "within each region and reused at every time"
        ),
        "time_slices": time_results,
    }
