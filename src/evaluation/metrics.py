
import math

import torch


def calculate_metrics(predictions, targets, include_r2=False):
    """
    Calculate regression metrics between predictions and reference targets.

    Relative L2 error is undefined when the reference norm is zero.
    In that case, relative_l2_error is returned as None.
    """

    if not isinstance(predictions, torch.Tensor):
        raise TypeError("predictions must be a torch.Tensor")

    if not isinstance(targets, torch.Tensor):
        raise TypeError("targets must be a torch.Tensor")

    if predictions.shape != targets.shape:
        raise ValueError(
            "predictions and targets must have the same shape"
        )
    if predictions.device != targets.device:
        raise ValueError("predictions and targets must be on the same device")
    if not predictions.is_floating_point() or not targets.is_floating_point():
        raise TypeError("predictions and targets must be floating-point tensors")

    if predictions.numel() == 0:
        raise ValueError(
            "predictions and targets cannot be empty"
        )

    if not torch.isfinite(predictions).all():
        raise ValueError("predictions contain non-finite values")

    if not torch.isfinite(targets).all():
        raise ValueError("targets contain non-finite values")

    calculations_predictions = predictions.to(dtype=torch.float64)
    calculations_targets = targets.to(dtype=torch.float64)
    errors = calculations_predictions - calculations_targets
    if not torch.isfinite(errors).all():
        raise FloatingPointError("Prediction errors are non-finite.")

    absolute_errors = torch.abs(errors)
    mae = torch.sum(absolute_errors / errors.numel())

    def stable_vector_norm(values):
        scale = torch.max(torch.abs(values))
        if scale.item() == 0.0:
            return scale
        return scale * torch.linalg.vector_norm(values / scale)

    rmse = stable_vector_norm(errors) / math.sqrt(errors.numel())
    max_error = torch.max(torch.abs(errors))

    denominator = stable_vector_norm(calculations_targets)
    numerator = stable_vector_norm(errors)

    if denominator.item() == 0.0:
        relative_l2 = None
    else:
        relative_l2 = (numerator / denominator).item()

    result = {
        "mae": mae.item(),
        "rmse": rmse.item(),
        "max_absolute_error": max_error.item(),
        "relative_l2_error": relative_l2,
    }
    if include_r2:
        target_centered = calculations_targets - torch.mean(calculations_targets)
        target_variance = torch.sum(target_centered * target_centered)
        residual_sum = torch.sum(errors * errors)
        if target_variance.item() == 0.0:
            result["r2"] = 1.0 if residual_sum.item() == 0.0 else None
        else:
            r2 = 1.0 - residual_sum.item() / target_variance.item()
            result["r2"] = r2
    if any(
        not torch.isfinite(torch.tensor(value, dtype=torch.float64))
        for value in result.values()
        if value is not None
    ):
        raise FloatingPointError("Calculated metrics contain non-finite values.")
    return result
