
import pytest
import torch

from src.data.data_generator import (
    generate_analytical_dataset,
    load_dataset,
    save_dataset,
    validate_thermal_dataset,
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


def test_dataset_load_validates_saved_payload(tmp_path):
    points, temperatures = generate_analytical_dataset(10)
    path = tmp_path / "valid.pt"
    torch.save({"points": points, "temperatures": temperatures}, path)

    loaded_points, loaded_temperatures = load_dataset(path)
    assert torch.equal(loaded_points, points)
    assert torch.equal(loaded_temperatures, temperatures)

    invalid_path = tmp_path / "invalid.pt"
    torch.save({"points": points}, invalid_path)
    with pytest.raises(ValueError, match="exactly"):
        load_dataset(invalid_path)


def test_dataset_load_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(tmp_path / "missing.pt")


def test_invalid_sample_count_is_rejected():
    with pytest.raises(ValueError):
        generate_analytical_dataset(0)


def test_invalid_diffusion_is_rejected():
    with pytest.raises(ValueError):
        generate_analytical_dataset(100, diffusion=-1)


def test_dataset_save_rejects_non_finite_and_out_of_domain_values(tmp_path):
    points, temperatures = generate_analytical_dataset(10)

    non_finite_points = points.clone()
    non_finite_points[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        save_dataset(
            non_finite_points,
            temperatures,
            tmp_path / "non_finite.pt",
        )

    out_of_domain = points.clone()
    out_of_domain[0, 0] = 1.1
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        save_dataset(
            out_of_domain,
            temperatures,
            tmp_path / "out_of_domain.pt",
        )


def test_dataset_save_refuses_to_overwrite_existing_file(tmp_path):
    points, temperatures = generate_analytical_dataset(10)
    output = tmp_path / "thermal_dataset.pt"
    save_dataset(points, temperatures, output)

    with pytest.raises(FileExistsError):
        save_dataset(points, temperatures, output)


def test_dataset_save_rejects_empty_dataset(tmp_path):
    with pytest.raises(ValueError, match="cannot be empty"):
        save_dataset(
            torch.empty(0, 4),
            torch.empty(0, 1),
            tmp_path / "empty.pt",
        )


def test_dataset_generation_rejects_negative_seed():
    with pytest.raises(ValueError, match="non-negative"):
        generate_analytical_dataset(10, seed=-1)


def test_dataset_save_rejects_out_of_range_normalized_temperature(tmp_path):
    points, temperatures = generate_analytical_dataset(10)
    temperatures[0, 0] = 1.1

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        save_dataset(points, temperatures, tmp_path / "invalid.pt")


def test_validate_thermal_dataset_checks_analytical_values_and_boundaries():
    points, temperatures = generate_analytical_dataset(
        1000,
        diffusion=0.0030232183166720413,
        seed=123,
    )

    report = validate_thermal_dataset(
        points,
        temperatures,
        diffusion=0.0030232183166720413,
    )

    assert report["finite"] is True
    assert report["sample_count"] == 1000
    assert report["analytical_max_error"] < 1e-6


def test_validate_thermal_dataset_rejects_wrong_analytical_targets():
    points, temperatures = generate_analytical_dataset(
        100,
        diffusion=0.0030232183166720413,
    )
    temperatures = temperatures.clone()
    temperatures[0] += 0.05

    with pytest.raises(ValueError, match="analytical solution"):
        validate_thermal_dataset(
            points,
            temperatures,
            diffusion=0.0030232183166720413,
        )
