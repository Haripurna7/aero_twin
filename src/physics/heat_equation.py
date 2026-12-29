
import math
import numbers

import torch


class HeatEquation:
    def __init__(
        self,
        rho=4430.0,
        cp=560.0,
        k=7.5,
        source=0.0,
        length_scale=0.01,
        time_scale=0.1,
        temperature_scale=100.0,
    ):
        positive_parameters = {
            "rho": rho,
            "cp": cp,
            "k": k,
            "length_scale": length_scale,
            "time_scale": time_scale,
            "temperature_scale": temperature_scale,
        }
        for name, value in positive_parameters.items():
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise TypeError(f"{name} must be numeric.")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        if isinstance(source, bool) or not isinstance(source, numbers.Real):
            raise TypeError("source must be numeric.")
        if not math.isfinite(source):
            raise ValueError("source must be finite.")

        self.rho = rho
        self.cp = cp
        self.k = k
        self.source = source

        self.length_scale = length_scale
        self.time_scale = time_scale
        self.temperature_scale = temperature_scale

        diffusion_denominator = rho * cp * length_scale**2
        source_denominator = rho * cp * temperature_scale
        if (
            not math.isfinite(diffusion_denominator)
            or diffusion_denominator <= 0
            or not math.isfinite(source_denominator)
            or source_denominator <= 0
        ):
            raise ValueError("Derived physical parameter scales are invalid.")

        self.diffusion = (
            k * time_scale
            / diffusion_denominator
        )

        self.source_term = (
            source * time_scale
            / source_denominator
        )
        if not math.isfinite(self.diffusion) or self.diffusion <= 0:
            raise ValueError("Derived diffusion must be positive and finite.")
        if not math.isfinite(self.source_term):
            raise ValueError("Derived source term must be finite.")

    @staticmethod
    def _gradient(output, points):
        """
        Calculate gradients safely, including constant functions.
        """
        if not output.requires_grad:
            return torch.zeros_like(points)

        gradient = torch.autograd.grad(
            outputs=output,
            inputs=points,
            grad_outputs=torch.ones_like(output),
            create_graph=True,
            allow_unused=True,
        )[0]

        if gradient is None:
            return torch.zeros_like(points)
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("Non-finite derivative from the model.")

        return gradient

    def derivatives(self, model, points):
        if not isinstance(points, torch.Tensor):
            raise TypeError("points must be a PyTorch tensor.")
        if not callable(model):
            raise TypeError("model must be callable.")
        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError("points must have shape (N, 4).")
        if points.shape[0] == 0:
            raise ValueError("points cannot be empty.")
        if not points.is_floating_point():
            raise TypeError("points must have a floating-point dtype.")
        if not torch.isfinite(points).all():
            raise ValueError("points contain non-finite values.")
        if not torch.all((points >= 0.0) & (points <= 1.0)):
            raise ValueError("All input coordinates must lie in [0, 1].")

        points = points.clone().detach().requires_grad_(True)

        with torch.enable_grad():
            temperature = model(points)
            if not isinstance(temperature, torch.Tensor):
                raise TypeError("model output must be a PyTorch tensor.")
            if temperature.shape != (points.shape[0], 1):
                raise ValueError("model output must have shape (N, 1).")
            if not temperature.is_floating_point():
                raise TypeError("model output must have a floating-point dtype.")
            if temperature.device != points.device:
                raise ValueError(
                    "model output and points must be on the same device."
                )
            if not torch.isfinite(temperature).all():
                raise ValueError("model output contains non-finite values.")

            grad = self._gradient(temperature, points)

            u_x = grad[:, 0:1]
            u_y = grad[:, 1:2]
            u_z = grad[:, 2:3]
            u_t = grad[:, 3:4]

            grad_x = self._gradient(u_x, points)
            grad_y = self._gradient(u_y, points)
            grad_z = self._gradient(u_z, points)

            u_xx = grad_x[:, 0:1]
            u_yy = grad_y[:, 1:2]
            u_zz = grad_z[:, 2:3]

            laplacian = u_xx + u_yy + u_zz

            return u_t, laplacian

    def residual(self, model, points):
        u_t, laplacian = self.derivatives(model, points)

        residual = (
            u_t
            - self.diffusion * laplacian
            - self.source_term
        )
        if not torch.isfinite(residual).all():
            raise FloatingPointError("Heat-equation residual is non-finite.")
        return residual
