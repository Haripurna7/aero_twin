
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
        self.rho = rho
        self.cp = cp
        self.k = k
        self.source = source

        self.length_scale = length_scale
        self.time_scale = time_scale
        self.temperature_scale = temperature_scale

        self.diffusion = (
            k * time_scale
            / (rho * cp * length_scale**2)
        )

        self.source_term = (
            source * time_scale
            / (rho * cp * temperature_scale)
        )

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

        return gradient

    def derivatives(self, model, points):
        points = points.clone().detach().requires_grad_(True)

        temperature = model(points)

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

        return (
            u_t
            - self.diffusion * laplacian
            - self.source_term
        )
