
import pytest
import torch
import torch.nn as nn

from src.evaluation.spatial_analysis import evaluate_spatial_regions


class ZeroModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, points):
        return torch.zeros(
            (points.shape[0], 1),
            dtype=points.dtype,
            device=points.device,
        ) + self.bias * 0.0


def run_evaluation(**overrides):
    arguments = {
        "model": ZeroModel(),
        "diffusion": 0.0030232183166720413,
        "time_points": [0.0, 0.5, 1.0],
        "regions_per_axis": 2,
        "samples_per_region": 20,
        "seed": 42,
        "device": "cpu",
    }
    arguments.update(overrides)
    return evaluate_spatial_regions(**arguments)


def test_spatial_evaluation_returns_all_regions_and_metrics():
    result = run_evaluation()

    assert result["regions_per_axis"] == 2
    assert result["total_regions"] == 8
    assert result["samples_per_region"] == 20
    assert result["total_samples_per_time"] == 160
    assert len(result["time_slices"]) == 3

    for time_slice in result["time_slices"]:
        assert len(time_slice["regions"]) == 8

        for region in time_slice["regions"]:
            assert region["sample_count"] == 20
            assert region["mae"] >= 0.0
            assert region["rmse"] >= 0.0
            assert region["max_absolute_error"] >= 0.0
            assert region["relative_l2_error"] is not None


def test_spatial_evaluation_covers_entire_domain():
    result = run_evaluation()

    regions = result["time_slices"][0]["regions"]

    assert len({region["region_id"] for region in regions}) == 8

    for region in regions:
        lower = region["lower_bounds"]
        upper = region["upper_bounds"]

        assert all(0.0 <= value < 1.0 for value in lower)
        assert all(0.0 < value <= 1.0 for value in upper)

        for axis in range(3):
            assert upper[axis] > lower[axis]


def test_spatial_evaluation_is_reproducible():
    assert run_evaluation() == run_evaluation()


def test_spatial_evaluation_rejects_empty_times():
    with pytest.raises(ValueError):
        run_evaluation(time_points=[])


@pytest.mark.parametrize(
    "time_points",
    [[-0.1], [1.1], [float("nan")]],
)
def test_spatial_evaluation_rejects_invalid_times(time_points):
    with pytest.raises(ValueError):
        run_evaluation(time_points=time_points)


def test_spatial_evaluation_rejects_duplicate_times():
    with pytest.raises(ValueError):
        run_evaluation(time_points=[0.0, 0.5, 0.5])


@pytest.mark.parametrize("value", [0, -1])
def test_spatial_evaluation_rejects_invalid_region_count(value):
    with pytest.raises(ValueError):
        run_evaluation(regions_per_axis=value)


@pytest.mark.parametrize("value", [0, -1])
def test_spatial_evaluation_rejects_invalid_sample_count(value):
    with pytest.raises(ValueError):
        run_evaluation(samples_per_region=value)


def test_spatial_evaluation_restores_training_state():
    model = ZeroModel()
    model.train()

    run_evaluation(model=model)

    assert model.training is True
