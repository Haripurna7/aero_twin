
# AeroTwin – Thermal Mathematical Model

## 1. Problem Definition

AeroTwin is a simulation-based prototype for predicting transient heat conduction using Physics-Informed Neural Networks (PINNs).

The initial benchmark models heat transfer inside a homogeneous three-dimensional cubic domain. It is designed to verify the governing thermal equation, automatic differentiation, neural-network architecture, and physics-based loss functions.

This is a simplified numerical benchmark, not an experimentally validated turbine blade model.

## 2. Governing Heat Conduction Equation

The transient heat conduction equation is:

\[
\rho c_p \frac{\partial T}{\partial t}
=
k \nabla^2 T + Q
\]

Where:

- \(\rho\): Material density (kg/m³)
- \(c_p\): Specific heat capacity (J/(kg·K))
- \(k\): Thermal conductivity (W/(m·K))
- \(T\): Temperature (K)
- \(t\): Physical time (s)
- \(Q\): Volumetric heat generation (W/m³)

For the initial benchmark, internal heat generation is assumed to be zero:

\[
Q=0
\]

Therefore:

\[
\frac{\partial T}{\partial t}
=
\alpha \nabla^2 T
\]

where thermal diffusivity is:

\[
\alpha=\frac{k}{\rho c_p}
\]

## 3. Dimensionless Variables

The physical coordinates and temperature are normalized to improve numerical conditioning.

Define:

\[
X=\frac{x}{L},\quad
Y=\frac{y}{L},\quad
Z=\frac{z}{L}
\]

\[
\tau=\frac{t}{t_c}
\]

\[
u=\frac{T-T_{\mathrm{ref}}}{\Delta T}
\]

Where:

- \(L\): Characteristic length (m)
- \(t_c\): Characteristic time (s)
- \(T_{\mathrm{ref}}\): Reference temperature (K)
- \(\Delta T\): Temperature scale (K)
- \(X,Y,Z\): Normalized spatial coordinates
- \(\tau\): Normalized time
- \(u\): Normalized temperature

Physical temperature is recovered using:

\[
T=T_{\mathrm{ref}}+\Delta T\,u
\]

## 4. Dimensionless Governing Equation

Substituting the normalized variables into the heat equation gives:

\[
\frac{\partial u}{\partial \tau}
-
D\nabla^2 u
-
S=0
\]

where:

\[
D=\frac{k t_c}{\rho c_p L^2}
\]

and the normalized volumetric source term is:

\[
S=\frac{Q t_c}{\rho c_p\Delta T}
\]

For the initial benchmark, \(Q=0\), so \(S=0\).

The dimensionless PDE becomes:

\[
\boxed{
\frac{\partial u}{\partial \tau}
-
D\nabla^2u=0
}
\]

The PINN physics residual is:

\[
f=
\frac{\partial u}{\partial \tau}
-
D\left(
\frac{\partial^2u}{\partial X^2}
+
\frac{\partial^2u}{\partial Y^2}
+
\frac{\partial^2u}{\partial Z^2}
\right)
\]

The physics loss penalizes deviations of this residual from zero.

## 5. Computational Domain and Network Interface

The normalized spatial domain is:

\[
0\leq X,Y,Z\leq 1
\]

The normalized time domain is:

\[
0\leq\tau\leq 1
\]

The PINN receives four inputs:

\[
[X,Y,Z,\tau]
\]

It produces one output:

\[
u(X,Y,Z,\tau)
\]

The current implementation uses a fully connected feed-forward neural network with configurable hidden-layer widths and Tanh activation functions.

Default hidden-layer architecture:

\[
4\rightarrow64\rightarrow64\rightarrow64\rightarrow64\rightarrow1
\]

## 6. Material Parameters and Scaling

The initial benchmark uses illustrative thermal properties.

| Parameter | Value | Unit |
|---|---:|---|
| Density (\(\rho\)) | 4430 | kg/m³ |
| Specific heat (\(c_p\)) | 560 | J/(kg·K) |
| Thermal conductivity (\(k\)) | 7.5 | W/(m·K) |
| Characteristic length (\(L\)) | 0.01 | m |
| Characteristic time (\(t_c\)) | 0.1 | s |
| Reference temperature (\(T_{\mathrm{ref}}\)) | 300 | K |
| Temperature scale (\(\Delta T\)) | 100 | K |
| Internal heat generation (\(Q\)) | 0 | W/m³ |

The dimensionless diffusion coefficient is:

\[
D=
\frac{7.5(0.1)}
{4430(560)(0.01)^2}
\]

\[
\boxed{D\approx0.003023}
\]

These values are illustrative assumptions, not experimentally measured turbine operating conditions.

## 7. Initial Condition

A non-uniform initial temperature distribution is used to create a meaningful heat diffusion problem.

The normalized initial condition is:

\[
\boxed{
u(X,Y,Z,0)=
\sin(\pi X)\sin(\pi Y)\sin(\pi Z)
}
\]

The corresponding physical temperature is:

\[
T(X,Y,Z,0)=
300+
100\sin(\pi X)\sin(\pi Y)\sin(\pi Z)
\]

This condition creates a spatially varying temperature field that evolves over time through heat conduction.

## 8. Boundary Conditions

The normalized temperature is fixed to zero on all six spatial boundaries.

\[
u(0,Y,Z,\tau)=0
\]

\[
u(1,Y,Z,\tau)=0
\]

\[
u(X,0,Z,\tau)=0
\]

\[
u(X,1,Z,\tau)=0
\]

\[
u(X,Y,0,\tau)=0
\]

\[
u(X,Y,1,\tau)=0
\]

In physical temperature terms:

\[
T=T_{\mathrm{ref}}=300\text{ K}
\]

These are homogeneous Dirichlet boundary conditions.

## 9. Analytical Reference Solution

For the homogeneous heat equation with the specified initial and boundary conditions, an analytical reference solution is available:

\[
\boxed{
u(X,Y,Z,\tau)=
\sin(\pi X)\sin(\pi Y)\sin(\pi Z)
e^{-3\pi^2D\tau}
}
\]

The corresponding physical temperature is:

\[
T=300+100u
\]

This solution provides a mathematical reference for evaluating the PINN prediction.

It is an analytical benchmark, not experimental validation of a real turbine blade.

## 10. PINN Training Objective

The PINN combines three loss components.

### 10.1 PDE Residual Loss

The PDE loss penalizes violations of the governing heat equation:

\[
L_{\mathrm{PDE}}=
\frac{1}{N_f}
\sum_{i=1}^{N_f} f_i^2
\]

Here, \(N_f\) is the number of collocation points.

### 10.2 Initial Condition Loss

The initial condition loss ensures that predicted temperature matches the prescribed initial distribution:

\[
L_{\mathrm{IC}}=
\frac{1}{N_0}
\sum_{i=1}^{N_0}
\left(u_{\mathrm{pred},i}-u_{\mathrm{initial},i}\right)^2
\]

Initial-condition points have \(\tau=0\).

### 10.3 Boundary Condition Loss

The boundary loss enforces zero normalized temperature on the six spatial boundaries:

\[
L_{\mathrm{BC}}=
\frac{1}{N_b}
\sum_{i=1}^{N_b}u_{\mathrm{boundary},i}^2
\]

### 10.4 Total Loss

The weighted total training loss is:

\[
\boxed{
L_{\mathrm{total}}=
\lambda_{\mathrm{PDE}}L_{\mathrm{PDE}}
+
\lambda_{\mathrm{IC}}L_{\mathrm{IC}}
+
\lambda_{\mathrm{BC}}L_{\mathrm{BC}}
}
\]

The \(\lambda\) values control the relative contribution of each loss component.

## 11. Training Point Sampling

The current sampling module generates three categories of points.

| Point category | Sampling domain | Purpose |
|---|---|---|
| Collocation | Interior of the space-time domain | Enforce the PDE |
| Initial | Spatial domain at \(\tau=0\) | Enforce initial temperature |
| Boundary | Six spatial faces, with time in [0,1] | Enforce boundary temperature |

All generated coordinates are normalized.

The boundary sampler distributes points across the six cube faces.

## 12. Assumptions

The initial benchmark uses the following assumptions:

1. Homogeneous material properties.
2. Constant density.
3. Constant specific heat capacity.
4. Constant thermal conductivity.
5. Isotropic heat conduction.
6. No internal heat generation.
7. No fluid-structure interaction.
8. Simplified cubic geometry.
9. Fixed reference-temperature boundaries.

## 13. Model Limitations

The current benchmark verifies the mathematical and computational foundation of the thermal PINN.

It does not yet represent:

- Actual turbine blade geometry.
- Complex internal cooling passages.
- Temperature-dependent material properties.
- Convective and radiative boundary conditions.
- Experimental turbine sensor measurements.
- Real turbine operating conditions.

These features require additional modeling, implementation, and validation.

## 14. Validation Strategy

The PINN should be evaluated against the analytical reference solution.

Planned validation metrics include:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Maximum absolute temperature error.
- PDE residual error.

The analytical solution provides a numerical reference. It must not be presented as experimental validation.

## 15. Implementation Mapping

| Mathematical component | Implementation |
|---|---|
| Dimensionless heat equation | `src/physics/heat_equation.py` |
| Automatic differentiation | `src/physics/heat_equation.py` |
| PINN architecture | `src/models/pinn_model.py` |
| PDE loss | `src/training/losses.py` |
| Initial-condition loss | `src/training/losses.py` |
| Boundary-condition loss | `src/training/losses.py` |
| Collocation sampling | `src/training/sampling.py` |
| Initial-point sampling | `src/training/sampling.py` |
| Boundary-point sampling | `src/training/sampling.py` |

The training orchestration and analytical validation modules are future implementation tasks.
