
import pytest
import torch

from src.data.data_generator import (
    generate_analytical_dataset,
    save_dataset,
)


def test_dataset_shapes():
    points, temperatures = generate_analytical_dataset(1000)

    assert points.shape == (1000, 4)
    assert temperatures.shape == (1000, 1)


def test_dataset_values_are_in_valid_range():
    points, temperatures = generate_analytical_dataset(1000)

    assert torch.all(points >= 0)
    assert torch.all(points <= 1)

    assert torch.all(temperatures >= 0)
    assert torch.all(temperatures <= 1)


def test_dataset_generation_is_reproducible():
    points1, temperatures1 = generate_analytical_dataset(
        100,
        seed=123,
    )

    points2, temperatures2 = generate_analytical_dataset(
        100,
        seed=123,
    )

    assert torch.equal(points1, points2)
    assert torch.equal(temperatures1, temperatures2)


def test_different_seeds_produce_different_points():
    points1, _ = generate_analytical_dataset(100, seed=10)
    points2, _ = generate_analytical_dataset(100, seed=20)

    assert not torch.equal(points1, points2)


def test_dataset_can_be_saved_and_loaded(tmp_path):
    points, temperatures = generate_analytical_dataset(100)

    output = tmp_path / "thermal_dataset.pt"

    save_dataset(points, temperatures, output)

    loaded = torch.load(
        output,
        map_location="cpu",
        weights_only=True,
    )

    assert torch.equal(loaded["points"], points)
    assert torch.equal(loaded["temperatures"], temperatures)


def test_invalid_sample_count_is_rejected():
    with pytest.raises(ValueError):
        generate_analytical_dataset(0)


def test_invalid_diffusion_is_rejected():
    with pytest.raises(ValueError):
        generate_analytical_dataset(100, diffusion=-1)
