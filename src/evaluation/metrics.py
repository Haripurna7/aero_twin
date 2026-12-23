
import torch


def calculate_metrics(predictions, targets):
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

    if predictions.numel() == 0:
        raise ValueError(
            "predictions and targets cannot be empty"
        )

    if not torch.isfinite(predictions).all():
        raise ValueError("predictions contain non-finite values")

    if not torch.isfinite(targets).all():
        raise ValueError("targets contain non-finite values")

    errors = predictions - targets

    mae = torch.mean(torch.abs(errors))
    rmse = torch.sqrt(torch.mean(errors ** 2))
    max_error = torch.max(torch.abs(errors))

    denominator = torch.linalg.vector_norm(targets)
    numerator = torch.linalg.vector_norm(errors)

    if denominator.item() == 0.0:
        relative_l2 = None
    else:
        relative_l2 = (numerator / denominator).item()

    return {
        "mae": mae.item(),
        "rmse": rmse.item(),
        "max_absolute_error": max_error.item(),
        "relative_l2_error": relative_l2,
    }
