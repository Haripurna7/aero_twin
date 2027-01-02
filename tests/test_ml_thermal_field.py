import torch

from scripts.export_ml_thermal_field import build_field_grid


def test_field_grid_has_consistent_slice_layout():
    times = [0.0, 0.25, 1.0]
    points = build_field_grid(times, 5)

    assert points.shape == (375, 4)
    assert torch.equal(points[0], torch.tensor([0.1, 0.1, 0.1, 0.0]))
    assert torch.equal(
        points[-1],
        torch.tensor([0.9, 0.9, 0.9, 1.0]),
    )
    assert torch.all((points >= 0) & (points <= 1))
