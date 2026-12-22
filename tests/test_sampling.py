
import pytest
import torch

from src.training.sampling import (
    sample_collocation_points,
    sample_initial_points,
    sample_boundary_points,
)


def test_collocation_points_shape_and_range():
    points = sample_collocation_points(1000)

    assert points.shape == (1000, 4)
    assert torch.all(points >= 0.0)
    assert torch.all(points <= 1.0)


def test_initial_points_have_zero_time():
    points = sample_initial_points(500)

    assert points.shape == (500, 4)
    assert torch.all(points[:, 3] == 0.0)
    assert torch.all(points[:, :3] >= 0.0)
    assert torch.all(points[:, :3] <= 1.0)


def test_boundary_points_lie_on_cube_faces():
    points = sample_boundary_points(600)

    assert points.shape == (600, 4)

    xyz = points[:, :3]

    on_face = torch.isclose(xyz, torch.zeros_like(xyz)) | (
        torch.isclose(xyz, torch.ones_like(xyz))
    )

    assert torch.all(torch.any(on_face, dim=1))


def test_boundary_sampling_covers_all_six_faces():
    points = sample_boundary_points(600)

    xyz = points[:, :3]

    face_counts = [
        torch.sum(xyz[:, 0] == 0.0),
        torch.sum(xyz[:, 0] == 1.0),
        torch.sum(xyz[:, 1] == 0.0),
        torch.sum(xyz[:, 1] == 1.0),
        torch.sum(xyz[:, 2] == 0.0),
        torch.sum(xyz[:, 2] == 1.0),
    ]

    assert all(count.item() > 0 for count in face_counts)


def test_boundary_time_is_within_domain():
    points = sample_boundary_points(300)

    assert torch.all(points[:, 3] >= 0.0)
    assert torch.all(points[:, 3] <= 1.0)


@pytest.mark.parametrize(
    "sampling_function",
    [
        sample_collocation_points,
        sample_initial_points,
        sample_boundary_points,
    ],
)
def test_sampling_rejects_zero_points(sampling_function):
    with pytest.raises(ValueError):
        sampling_function(0)


@pytest.mark.parametrize(
    "sampling_function",
    [
        sample_collocation_points,
        sample_initial_points,
        sample_boundary_points,
    ],
)
def test_sampling_rejects_negative_points(sampling_function):
    with pytest.raises(ValueError):
        sampling_function(-10)


def test_sampling_supports_float64():
    points = sample_collocation_points(20, dtype=torch.float64)

    assert points.dtype == torch.float64
    assert points.shape == (20, 4)


def test_sampling_supports_reproducible_generator():
    generator_a = torch.Generator().manual_seed(42)
    generator_b = torch.Generator().manual_seed(42)

    points_a = sample_collocation_points(
        20,
        generator=generator_a,
    )
    points_b = sample_collocation_points(
        20,
        generator=generator_b,
    )

    assert torch.equal(points_a, points_b)
