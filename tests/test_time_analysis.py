import pytest
import torch
import torch.nn as nn

from src.evaluation.time_analysis import evaluate_time_slices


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


def test_time_slice_evaluation_returns_all_metrics():
    model = ZeroModel()

    result = evaluate_time_slices(
        model=model,
        diffusion=0.0030232183166720413,
        time_points=[0.0, 0.5, 1.0],
        n_spatial_samples=100,
        seed=42,
        device="cpu",
    )

    assert result["random_seed"] == 42
    assert result["spatial_sample_count"] == 100
    assert len(result["time_slices"]) == 3

    for item, expected_time in zip(
        result["time_slices"],
        [0.0, 0.5, 1.0],
    ):
        assert item["time"] == expected_time
        assert item["sample_count"] == 100
        assert item["mae"] >= 0.0
        assert item["rmse"] >= 0.0
        assert item["max_absolute_error"] >= 0.0
        assert item["relative_l2_error"] is not None


def test_time_slice_evaluation_is_reproducible():
    model = ZeroModel()

    first = evaluate_time_slices(
        model,
        diffusion=0.0030232183166720413,
        time_points=[0.0, 0.5, 1.0],
        n_spatial_samples=100,
        seed=42,
        device="cpu",
    )

    second = evaluate_time_slices(
        model,
        diffusion=0.0030232183166720413,
        time_points=[0.0, 0.5, 1.0],
        n_spatial_samples=100,
        seed=42,
        device="cpu",
    )

    assert first == second


def test_time_slice_evaluation_rejects_empty_time_points():
    with pytest.raises(ValueError):
        evaluate_time_slices(
            ZeroModel(),
            diffusion=0.003,
            time_points=[],
        )


@pytest.mark.parametrize("time_points", [[-0.1], [1.1], [float("nan")]])
def test_time_slice_evaluation_rejects_invalid_times(time_points):
    with pytest.raises(ValueError):
        evaluate_time_slices(
            ZeroModel(),
            diffusion=0.003,
            time_points=time_points,
        )


def test_time_slice_evaluation_rejects_duplicate_times():
    with pytest.raises(ValueError):
        evaluate_time_slices(
            ZeroModel(),
            diffusion=0.003,
            time_points=[0.0, 0.5, 0.5],
        )


@pytest.mark.parametrize("sample_count", [0, -1, 1.5, True])
def test_time_slice_evaluation_rejects_invalid_sample_count(sample_count):
    with pytest.raises(ValueError):
        evaluate_time_slices(
            ZeroModel(),
            diffusion=0.003,
            time_points=[0.0],
            n_spatial_samples=sample_count,
        )


def test_time_slice_evaluation_restores_model_training_state():
    model = ZeroModel()
    model.train()

    evaluate_time_slices(
        model,
        diffusion=0.003,
        time_points=[0.0, 0.5],
        n_spatial_samples=20,
    )

    assert model.training is True