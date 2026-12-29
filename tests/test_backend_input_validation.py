import pytest
import torch

from scripts.analyze_prediction_error_distribution import (
    calculate_error_distribution,
)
from src.models.pinn_model import PINN


@pytest.mark.parametrize(
    "points,error",
    [
        ([], TypeError),
        (torch.ones(2, 3), ValueError),
        (torch.ones(2, 4, dtype=torch.int64), TypeError),
    ],
)
def test_pinn_rejects_non_tensor_malformed_and_non_floating_points(
    points,
    error,
):
    with pytest.raises(error):
        PINN(hidden_layers=(4,))(points)


def test_pinn_rejects_non_finite_points():
    points = torch.rand(2, 4)
    points[0, 0] = float("nan")

    with pytest.raises(ValueError, match="non-finite"):
        PINN(hidden_layers=(4,))(points)


def test_pinn_rejects_input_dtype_mismatch():
    with pytest.raises(ValueError, match="same dtype"):
        PINN(hidden_layers=(4,)).double()(torch.rand(2, 4))


def test_pinn_rejects_input_device_mismatch():
    model = PINN(hidden_layers=(4,)).to("meta")

    with pytest.raises(ValueError, match="same device"):
        model(torch.rand(2, 4))


@pytest.mark.parametrize(
    "predictions,targets,error",
    [
        (torch.ones(2, 1, dtype=torch.int64), torch.ones(2, 1), TypeError),
        (torch.ones(2, 1), torch.ones(2, 1, dtype=torch.int64), TypeError),
        (
            torch.ones(2, 1),
            torch.ones(2, 1, device="meta"),
            ValueError,
        ),
    ],
)
def test_error_distribution_rejects_dtype_or_device_mismatch(
    predictions,
    targets,
    error,
):
    with pytest.raises(error):
        calculate_error_distribution(predictions, targets)


def test_error_distribution_supports_low_precision_inputs():
    predictions = torch.tensor([[0.5], [1.5]], dtype=torch.float16)
    targets = torch.tensor([[0.0], [1.0]], dtype=torch.float16)

    result = calculate_error_distribution(predictions, targets)

    assert result["median_absolute_error"] == pytest.approx(0.5)
    assert result["max_absolute_error"] == pytest.approx(0.5)


def test_error_distribution_rejects_overflowed_finite_inputs():
    predictions = torch.tensor([[1.7e308]], dtype=torch.float64)
    targets = torch.tensor([[-1.7e308]], dtype=torch.float64)

    with pytest.raises(FloatingPointError, match="non-finite"):
        calculate_error_distribution(predictions, targets)
