
import torch
import torch.nn as nn


class PINN(nn.Module):
    """
    Physics-Informed Neural Network for 3D transient heat conduction.

    Inputs:
        X, Y, Z: normalized spatial coordinates
        tau: normalized time

    Output:
        u: normalized temperature
    """

    def __init__(
        self,
        input_dim=4,
        output_dim=1,
        hidden_layers=(64, 64, 64, 64),
    ):
        super().__init__()

        if (
            isinstance(input_dim, bool)
            or not isinstance(input_dim, int)
            or isinstance(output_dim, bool)
            or not isinstance(output_dim, int)
        ):
            raise TypeError("Input and output dimensions must be integers.")

        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("Input and output dimensions must be positive.")
        self.input_dim = input_dim
        self.output_dim = output_dim

        if not isinstance(hidden_layers, (tuple, list)) or not hidden_layers:
            raise ValueError("Hidden layers must be a non-empty sequence.")
        if any(
            isinstance(width, bool) or not isinstance(width, int)
            for width in hidden_layers
        ):
            raise TypeError("Hidden layer widths must be integers.")
        if any(width <= 0 for width in hidden_layers):
            raise ValueError("Hidden layers must contain positive neuron counts.")

        layers = []
        previous_dim = input_dim

        for width in hidden_layers:
            linear = nn.Linear(previous_dim, width)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)

            layers.append(linear)
            layers.append(nn.Tanh())

            previous_dim = width

        output_layer = nn.Linear(previous_dim, output_dim)
        nn.init.xavier_normal_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)

        layers.append(output_layer)

        self.network = nn.Sequential(*layers)

    def forward(self, points):
        if not isinstance(points, torch.Tensor):
            raise TypeError("points must be a PyTorch tensor.")
        if points.ndim != 2 or points.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input shape (batch_size, {self.input_dim})."
            )
        if not points.is_floating_point():
            raise TypeError("points must have a floating-point dtype.")
        if not torch.isfinite(points).all():
            raise ValueError("points contain non-finite values.")

        first_parameter = next(self.parameters())
        if points.device != first_parameter.device:
            raise ValueError(
                "points and model parameters must be on the same device."
            )
        if points.dtype != first_parameter.dtype:
            raise ValueError(
                "points and model parameters must have the same dtype."
            )
        return self.network(points)
