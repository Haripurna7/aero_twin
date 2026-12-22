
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

        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("Input and output dimensions must be positive.")

        if not hidden_layers or any(width <= 0 for width in hidden_layers):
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
        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError(
                "Expected input shape (batch_size, 4): X, Y, Z, tau."
            )

        return self.network(points)
