
import torch


class HeatEquation:
    def __init__(
        self,
        rho=4430.0,
        cp=560.0,
        k=7.5,
        source=0.0,
        length_scale=0.01,
        time_scale=10.0,
        temperature_scale=100.0
    ):
        self.rho = rho
        self.cp = cp
        self.k = k
        self.source = source

        self.length_scale = length_scale
        self.time_scale = time_scale
        self.temperature_scale = temperature_scale

        self.diffusion = (
            k * time_scale /
            (rho * cp * length_scale**2)
        )

        self.source_term = (
            source * time_scale /
            (rho * cp * temperature_scale)
        )

    def derivatives(self, model, points):
        points = points.clone().detach().requires_grad_(True)

        temperature = model(points)

        grad = torch.autograd.grad(
            temperature,
            points,
            grad_outputs=torch.ones_like(temperature),
            create_graph=True
        )[0]

        u_x = grad[:, 0:1]
        u_y = grad[:, 1:2]
        u_z = grad[:, 2:3]
        u_t = grad[:, 3:4]

        u_xx = torch.autograd.grad(
            u_x, points,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True
        )[0][:, 0:1]

        u_yy = torch.autograd.grad(
            u_y, points,
            grad_outputs=torch.ones_like(u_y),
            create_graph=True
        )[0][:, 1:2]

        u_zz = torch.autograd.grad(
            u_z, points,
            grad_outputs=torch.ones_like(u_z),
            create_graph=True
        )[0][:, 2:3]

        laplacian = u_xx + u_yy + u_zz

        return u_t, laplacian

    def residual(self, model, points):
        u_t, laplacian = self.derivatives(model, points)

        return (
            u_t
            - self.diffusion * laplacian
            - self.source_term
        )
