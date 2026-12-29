
import math
import numbers

import torch
import torch.nn.functional as F

from src.data.data_generator import validate_dataset
from src.models.pinn_model import PINN
from src.physics.heat_equation import HeatEquation
from src.training.losses import compute_total_loss
from src.training.losses import validate_loss_weights
from src.training.sampling import (
    sample_collocation_points,
    sample_initial_points,
    sample_boundary_points,
    select_residual_based_points,
)


def train_pinn(
    points,
    temperatures,
    epochs=1000,
    learning_rate=1e-3,
    batch_size=256,
    n_pde=256,
    n_initial=128,
    n_boundary=128,
    validation_fraction=0.2,
    seed=42,
    device=None,
    lambda_pde=1.0,
    lambda_ic=1.0,
    lambda_bc=1.0,
    adaptive_pde_sampling=False,
    n_pde_candidates=1024,
    adaptive_fraction=0.75,
):
    """
    Train a PINN using analytical temperature data and physics losses.

    ``epochs`` is retained for API compatibility, but each configured epoch
    performs one optimizer update from a randomly sampled minibatch with
    replacement. It does not represent a full pass over the training split.

    Adaptive PDE sampling is optional. When enabled, candidate points are
    ranked by absolute PDE residual and combined with randomly selected
    candidates to maintain spatial exploration.

    Returns:
        model: trained PINN
        history: dictionary containing training metrics
    """

    validate_dataset(points, temperatures)

    if points.shape[0] < 2:
        raise ValueError("At least two samples are required.")

    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs must be a positive integer.")

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    for name, count in (
        ("n_pde", n_pde),
        ("n_initial", n_initial),
        ("n_boundary", n_boundary),
    ):
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    if isinstance(learning_rate, bool) or not isinstance(
        learning_rate,
        numbers.Real,
    ):
        raise TypeError("learning_rate must be numeric.")

    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite.")

    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, numbers.Real)
    ):
        raise TypeError("validation_fraction must be numeric.")

    if (
        not math.isfinite(validation_fraction)
        or not 0 < validation_fraction < 1
    ):
        raise ValueError("validation_fraction must be between 0 and 1.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if seed < 0:
        raise ValueError("seed must be non-negative.")

    validate_loss_weights(lambda_pde, lambda_ic, lambda_bc)

    if not isinstance(adaptive_pde_sampling, bool):
        raise TypeError("adaptive_pde_sampling must be a boolean.")

    if adaptive_pde_sampling:
        if (
            isinstance(n_pde_candidates, bool)
            or not isinstance(n_pde_candidates, int)
            or n_pde_candidates <= 0
        ):
            raise ValueError(
                "n_pde_candidates must be a positive integer."
            )

        if n_pde_candidates < n_pde:
            raise ValueError(
                "n_pde_candidates must be greater than or equal to n_pde."
            )

        if (
            isinstance(adaptive_fraction, bool)
            or not isinstance(adaptive_fraction, (int, float))
            or not math.isfinite(adaptive_fraction)
            or not 0 <= adaptive_fraction <= 1
        ):
            raise ValueError(
                "adaptive_fraction must be between 0 and 1."
            )

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported training device: {device.type}")

    torch.manual_seed(seed)

    points = points.to(device=device, dtype=torch.float32)
    temperatures = temperatures.to(device=device, dtype=torch.float32)

    n_samples = points.shape[0]
    n_validation = max(1, int(n_samples * validation_fraction))
    n_training = n_samples - n_validation

    if n_training < 1:
        raise ValueError("Not enough samples for training.")

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    permutation = torch.randperm(
        n_samples,
        generator=generator,
        device=device,
    )

    train_indices = permutation[:n_training]
    validation_indices = permutation[n_training:]

    train_points = points[train_indices]
    train_temperatures = temperatures[train_indices]

    validation_points = points[validation_indices]
    validation_temperatures = temperatures[validation_indices]

    model = PINN().to(device)
    physics = HeatEquation()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    history = {
        "total_loss": [],
        "data_loss": [],
        "pde_loss": [],
        "initial_loss": [],
        "boundary_loss": [],
        "validation_loss": [],
    }

    for epoch in range(epochs):
        model.train()

        batch_indices = torch.randint(
            low=0,
            high=n_training,
            size=(min(batch_size, n_training),),
            generator=generator,
            device=device,
        )

        batch_points = train_points[batch_indices]
        batch_temperatures = train_temperatures[batch_indices]

        if adaptive_pde_sampling:
            candidate_points = sample_collocation_points(
                n_pde_candidates,
                device=device,
                generator=generator,
            )

            # Residual evaluation requires automatic differentiation.
            with torch.enable_grad():
                candidate_residuals = physics.residual(
                    model,
                    candidate_points,
                )

            pde_points = select_residual_based_points(
                candidate_points=candidate_points,
                residuals=candidate_residuals.detach(),
                n_points=n_pde,
                adaptive_fraction=adaptive_fraction,
                generator=generator,
            )

            del candidate_residuals

        else:
            # Preserve the original uniform sampling path.
            pde_points = sample_collocation_points(
                n_pde,
                device=device,
                generator=generator,
            )

        initial_points = sample_initial_points(
            n_initial,
            device=device,
            generator=generator,
        )

        boundary_points = sample_boundary_points(
            n_boundary,
            device=device,
            generator=generator,
        )

        optimizer.zero_grad()

        predictions = model(batch_points)
        if not isinstance(predictions, torch.Tensor):
            raise TypeError("Model predictions must be a PyTorch tensor.")
        if predictions.shape != batch_temperatures.shape:
            raise ValueError(
                "Model predictions must have the same shape as targets."
            )
        if not torch.isfinite(predictions).all():
            raise FloatingPointError(
                f"Non-finite model prediction at epoch {epoch + 1}."
            )
        loss_data = F.mse_loss(predictions, batch_temperatures)

        physics_losses = compute_total_loss(
            model=model,
            physics=physics,
            pde_points=pde_points,
            initial_points=initial_points,
            boundary_points=boundary_points,
            lambda_pde=lambda_pde,
            lambda_ic=lambda_ic,
            lambda_bc=lambda_bc,
        )

        total_loss = loss_data + physics_losses["total"]
        losses = {
            "total": total_loss,
            "data": loss_data,
            "pde": physics_losses["pde"],
            "initial": physics_losses["initial"],
            "boundary": physics_losses["boundary"],
        }
        for name, loss in losses.items():
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite {name} loss at epoch {epoch + 1}."
                )

        total_loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(
                parameter.grad
            ).all():
                raise FloatingPointError(
                    f"Non-finite gradient for {name} at epoch {epoch + 1}."
                )
        optimizer.step()
        if any(
            not torch.isfinite(parameter).all()
            for parameter in model.parameters()
        ):
            raise FloatingPointError(
                f"Non-finite model parameter at epoch {epoch + 1}."
            )

        model.eval()

        with torch.no_grad():
            validation_predictions = model(validation_points)
            if validation_predictions.shape != validation_temperatures.shape:
                raise ValueError(
                    "Validation predictions must have the same shape as targets."
                )

            validation_loss = F.mse_loss(
                validation_predictions,
                validation_temperatures,
            )
        if not torch.isfinite(validation_loss):
            raise FloatingPointError(
                f"Non-finite validation loss at epoch {epoch + 1}."
            )

        history["total_loss"].append(total_loss.item())
        history["data_loss"].append(loss_data.item())
        history["pde_loss"].append(physics_losses["pde"].item())
        history["initial_loss"].append(physics_losses["initial"].item())
        history["boundary_loss"].append(physics_losses["boundary"].item())
        history["validation_loss"].append(validation_loss.item())

        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(
                f"Optimizer update [{epoch + 1}/{epochs}] "
                f"Total: {total_loss.item():.6f} | "
                f"Data: {loss_data.item():.6f} | "
                f"PDE: {physics_losses['pde'].item():.6f} | "
                f"Validation: {validation_loss.item():.6f}"
            )

    return model, history
