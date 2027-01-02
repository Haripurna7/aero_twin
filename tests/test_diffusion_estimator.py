import torch

from src.inverse.diffusion_estimator import (
    estimate_diffusion,
    generate_mock_sensors,
)


TRUE_DIFFUSION = 0.0030232183166720413


def test_generate_mock_sensors_is_reproducible_and_finite():
    first = generate_mock_sensors(
        n_sensors=64,
        true_diffusion=TRUE_DIFFUSION,
        noise_std=0.001,
        seed=2027,
    )
    second = generate_mock_sensors(
        n_sensors=64,
        true_diffusion=TRUE_DIFFUSION,
        noise_std=0.001,
        seed=2027,
    )

    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])
    assert first[0].shape == (64, 4)
    assert first[1].shape == (64, 1)
    assert torch.isfinite(first[0]).all()
    assert torch.isfinite(first[1]).all()


def test_estimate_diffusion_recovers_known_value():
    points, temperatures = generate_mock_sensors(
        n_sensors=64,
        true_diffusion=TRUE_DIFFUSION,
        noise_std=0,
        seed=2027,
    )

    result = estimate_diffusion(
        points,
        temperatures,
        initial_diffusion=0.0015,
        true_diffusion=TRUE_DIFFUSION,
        iterations=120,
        bootstrap_samples=4,
        seed=2027,
    )

    assert result["estimated_diffusion"] > 0
    assert result["relative_error"] < 0.01
    assert result["sensor_mae"] < 0.01
    assert result["uncertainty_std"] >= 0
    assert len(result["loss_history"]) == 120


def test_estimator_rejects_invalid_sensor_shapes():
    points = torch.zeros(4, 3)
    temperatures = torch.zeros(4, 1)

    try:
        estimate_diffusion(points, temperatures)
    except ValueError:
        return

    raise AssertionError("Invalid sensor shape should be rejected.")
