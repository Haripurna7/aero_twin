import math
import numbers

import torch

from src.data.analytical_solution import analytical_solution
from src.data.data_generator import validate_dataset


def _validate_positive(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be numeric.")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")


def generate_mock_sensors(
    n_sensors=64,
    true_diffusion=0.0030232183166720413,
    noise_std=0.002,
    seed=2027,
):
    if isinstance(n_sensors, bool) or not isinstance(n_sensors, int):
        raise TypeError("n_sensors must be an integer.")
    if n_sensors <= 0:
        raise ValueError("n_sensors must be positive.")
    _validate_positive(true_diffusion, "true_diffusion")
    if isinstance(noise_std, bool) or not isinstance(noise_std, numbers.Real):
        raise TypeError("noise_std must be numeric.")
    if not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be non-negative and finite.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    points = torch.rand((n_sensors, 4), generator=generator, dtype=torch.float32)
    clean = analytical_solution(points, true_diffusion)
    if noise_std > 0:
        noise = torch.randn(
            clean.shape,
            generator=generator,
            dtype=clean.dtype,
        ) * noise_std
        temperatures = torch.clamp(clean + noise, 0.0, 1.0)
    else:
        temperatures = clean

    validate_dataset(points, temperatures)
    return points, temperatures


def _estimate_once(points, temperatures, initial_diffusion, iterations, bound, seed):
    generator = torch.Generator(device=points.device)
    generator.manual_seed(seed)
    diffusion_log = torch.nn.Parameter(
        torch.tensor(
            math.log(initial_diffusion),
            dtype=points.dtype,
            device=points.device,
        )
    )
    optimizer = torch.optim.Adam([diffusion_log], lr=0.05)
    history = []

    for _ in range(iterations):
        diffusion = torch.exp(diffusion_log).clamp(
            min=bound[0],
            max=bound[1],
        )
        spatial = (
            torch.sin(torch.pi * points[:, 0:1])
            * torch.sin(torch.pi * points[:, 1:2])
            * torch.sin(torch.pi * points[:, 2:3])
        )
        predicted = spatial * torch.exp(
            -3.0 * (torch.pi ** 2) * diffusion * points[:, 3:4]
        )
        loss = torch.mean((predicted - temperatures) ** 2)
        if not torch.isfinite(loss):
            raise FloatingPointError("Inverse-solver loss is non-finite.")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.item()))

    diffusion = torch.exp(diffusion_log).clamp(
        min=bound[0],
        max=bound[1],
    ).item()
    return diffusion, history


def estimate_diffusion(
    sensor_points,
    sensor_temperatures,
    initial_diffusion=0.0015,
    true_diffusion=None,
    iterations=300,
    bootstrap_samples=12,
    seed=2027,
):
    validate_dataset(sensor_points, sensor_temperatures)
    _validate_positive(initial_diffusion, "initial_diffusion")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("iterations must be a positive integer.")
    if (
        isinstance(bootstrap_samples, bool)
        or not isinstance(bootstrap_samples, int)
        or bootstrap_samples <= 0
    ):
        raise ValueError("bootstrap_samples must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    if true_diffusion is not None:
        _validate_positive(true_diffusion, "true_diffusion")

    device = sensor_points.device
    if sensor_temperatures.device != device:
        raise ValueError("sensor points and temperatures must share a device.")

    bound = (1e-5, 0.02)
    estimated, history = _estimate_once(
        sensor_points,
        sensor_temperatures,
        initial_diffusion,
        iterations,
        bound,
        seed,
    )

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    bootstrap_estimates = []
    n_sensors = sensor_points.shape[0]
    for sample_index in range(bootstrap_samples):
        indices = torch.randint(
            0,
            n_sensors,
            (n_sensors,),
            generator=generator,
            device=device,
        )
        bootstrap_estimate, _ = _estimate_once(
            sensor_points[indices],
            sensor_temperatures[indices],
            estimated,
            max(50, iterations // 3),
            bound,
            seed + sample_index + 1,
        )
        bootstrap_estimates.append(bootstrap_estimate)

    bootstrap_tensor = torch.tensor(bootstrap_estimates, dtype=torch.float64)
    uncertainty = float(torch.std(
        bootstrap_tensor,
        correction=1,
    ).item())

    predicted = analytical_solution(sensor_points, estimated)
    errors = predicted - sensor_temperatures
    mae = float(torch.mean(torch.abs(errors)).item())
    rmse = float(torch.sqrt(torch.mean(errors ** 2)).item())

    result = {
        "estimated_diffusion": estimated,
        "initial_diffusion": initial_diffusion,
        "uncertainty_std": uncertainty,
        "bootstrap_estimates": bootstrap_estimates,
        "loss_history": history,
        "sensor_mae": mae,
        "sensor_rmse": rmse,
        "sensor_count": n_sensors,
    }
    if true_diffusion is not None:
        result["true_diffusion"] = true_diffusion
        result["absolute_error"] = abs(estimated - true_diffusion)
        result["relative_error"] = abs(estimated - true_diffusion) / true_diffusion
    return result
