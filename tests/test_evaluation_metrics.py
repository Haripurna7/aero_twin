
import pytest
import torch

from src.evaluation.metrics import calculate_metrics


def test_metrics_for_perfect_predictions():
    targets = torch.tensor([[1.0], [2.0], [3.0]])
    predictions = targets.clone()

    metrics = calculate_metrics(predictions, targets)

    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["max_absolute_error"] == 0.0
    assert metrics["relative_l2_error"] == 0.0


def test_metrics_for_zero_reference():
    targets = torch.zeros(4, 1)
    predictions = torch.tensor([[1.0], [2.0], [3.0], [4.0]])

    metrics = calculate_metrics(predictions, targets)

    assert metrics["mae"] == pytest.approx(2.5)
    assert metrics["rmse"] == pytest.approx(
        torch.sqrt(torch.tensor(7.5)).item()
    )
    assert metrics["max_absolute_error"] == 4.0
    assert metrics["relative_l2_error"] is None


def test_metrics_for_nonzero_reference():
    targets = torch.tensor([[2.0], [4.0]])
    predictions = torch.tensor([[3.0], [5.0]])

    metrics = calculate_metrics(predictions, targets)

    assert metrics["mae"] == 1.0
    assert metrics["rmse"] == 1.0
    assert metrics["max_absolute_error"] == 1.0

    expected = torch.sqrt(torch.tensor(2.0)) / torch.sqrt(
        torch.tensor(20.0)
    )

    assert metrics["relative_l2_error"] == pytest.approx(
        expected.item()
    )


def test_metrics_reject_mismatched_shapes():
    with pytest.raises(ValueError):
        calculate_metrics(
            torch.zeros(3, 1),
            torch.zeros(4, 1),
        )


def test_metrics_reject_empty_tensors():
    with pytest.raises(ValueError):
        calculate_metrics(
            torch.empty(0, 1),
            torch.empty(0, 1),
        )


def test_metrics_reject_non_finite_predictions():
    predictions = torch.tensor([[float("nan")]])
    targets = torch.tensor([[1.0]])

    with pytest.raises(ValueError):
        calculate_metrics(predictions, targets)


def test_metrics_reject_non_finite_targets():
    predictions = torch.tensor([[1.0]])
    targets = torch.tensor([[float("inf")]])

    with pytest.raises(ValueError):
        calculate_metrics(predictions, targets)


def test_metrics_accumulate_low_precision_tensors_in_float64():
    predictions = torch.tensor([[0.5], [1.5]], dtype=torch.float16)
    targets = torch.tensor([[0.0], [1.0]], dtype=torch.float16)

    metrics = calculate_metrics(predictions, targets)

    assert metrics["mae"] == pytest.approx(0.5)
    assert metrics["rmse"] == pytest.approx(0.5)
    assert metrics["max_absolute_error"] == pytest.approx(0.5)


def test_metrics_rejects_unrepresentable_error():
    predictions = torch.tensor([[1.7e308]], dtype=torch.float64)
    targets = torch.tensor([[-1.7e308]], dtype=torch.float64)

    with pytest.raises(FloatingPointError, match="errors are non-finite"):
        calculate_metrics(predictions, targets)


def test_metrics_handles_large_finite_error_without_intermediate_overflow():
    predictions = torch.tensor([[1.0e200], [-1.0e200]], dtype=torch.float64)
    targets = torch.zeros_like(predictions)

    metrics = calculate_metrics(predictions, targets)

    assert metrics["mae"] == pytest.approx(1.0e200)
    assert metrics["rmse"] == pytest.approx(1.0e200)
    assert metrics["max_absolute_error"] == pytest.approx(1.0e200)


def test_metrics_rejects_integer_tensors():
    with pytest.raises(TypeError, match="floating-point"):
        calculate_metrics(torch.tensor([[1]]), torch.tensor([[1]]))


def test_metrics_include_r2_for_variable_targets():
    targets = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    predictions = torch.tensor([[1.0], [2.0], [2.5], [4.0]])

    metrics = calculate_metrics(predictions, targets, include_r2=True)

    assert metrics["r2"] == pytest.approx(0.95)
