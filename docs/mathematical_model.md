
# AeroTwin – Thermal Mathematical Model

## 1. Problem Definition

The initial prototype models transient heat conduction in a homogeneous three-dimensional solid domain.

## 2. Governing Equation

rho * cp * dT/dt = k * Laplacian(T) + Q

## 3. Thermal Diffusivity

alpha = k / (rho * cp)

## 4. Computational Domain

x, y, z in [0, 1]
t in [0, 1]

The spatial and temporal coordinates are dimensionless for the initial prototype.

## 5. Assumptions

1. Homogeneous material.
2. Constant thermal properties.
3. Isotropic heat conduction.
4. No internal heat generation in the initial benchmark.
5. No fluid-structure interaction.
6. Simplified cubic geometry.

## 6. Initial Condition

T(x,y,z,0) = 300 K

## 7. Boundary Condition

T = 300 K on all six spatial boundaries.

## 8. PINN Objective

Minimize the PDE residual together with initial and boundary condition errors.

## 9. Model Limitations

The simplified domain is a numerical verification model and does not represent actual turbine blade geometry.
