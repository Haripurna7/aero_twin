
# AeroTwin
## Physics-Informed Neural Network Based Turbine Blade Thermal Digital Twin

AeroTwin is a simulation-based thermal digital twin prototype that explores transient heat conduction prediction using Physics-Informed Neural Networks (PINNs).

The initial implementation models heat transfer in a simplified, homogeneous three-dimensional domain. PyTorch is used to construct the neural network and calculate physics-based training losses.

## Project Objectives

- Formulate the transient heat conduction equation.
- Implement a differentiable physics residual.
- Build a Physics-Informed Neural Network.
- Enforce PDE, initial-condition, and boundary-condition constraints.
- Generate collocation, initial, and boundary training points.
- Train and validate the PINN against an analytical solution.
- Extend the prototype toward turbine thermal monitoring and digital twin capabilities.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | Neural network and automatic differentiation |
| NumPy | Numerical operations |
| SciPy | Scientific computing |
| Matplotlib | Visualization |
| Pandas | Data handling |
| Pytest | Automated testing |

## Current Implementation

| Component | File | Status |
|---|---|---|
| Thermal PDE formulation | `src/physics/heat_equation.py` | Implemented |
| PINN architecture | `src/models/pinn_model.py` | Implemented |
| PDE loss | `src/training/losses.py` | Implemented |
| Initial-condition loss | `src/training/losses.py` | Implemented |
| Boundary-condition loss | `src/training/losses.py` | Implemented |
| Collocation-point sampling | `src/training/sampling.py` | Implemented |
| Initial-point sampling | `src/training/sampling.py` | Implemented |
| Boundary-point sampling | `src/training/sampling.py` | Implemented |
| Automated tests | `tests/` | 26 passing |

Training orchestration, analytical validation, inverse parameter estimation, sensor simulation, and application integration are planned extensions. They should be marked implemented only after their code and tests are complete.

## Mathematical Model

The prototype uses the dimensionless transient heat equation:

\[
\frac{\partial u}{\partial \tau}
-
D \nabla^2 u
= 0
\]

where:

\[
D = \frac{k t_c}{\rho c_p L^2}
\]

Parameters:

- \(u\): normalized temperature
- \(\tau\): normalized time
- \(k\): thermal conductivity
- \(\rho\): material density
- \(c_p\): specific heat capacity
- \(L\): characteristic length
- \(t_c\): characteristic time

The neural network receives four inputs:

`[X, Y, Z, tau]`

and predicts one output:

`u`

The current benchmark uses a unit cube with a sinusoidal initial temperature distribution and zero normalized temperature on all six spatial boundaries.

See `docs/mathematical_model.md` if that document is present in the repository.

## Installation

Clone the repository and enter the project directory:

```bash
git clone <repository-url>
cd aero_twin
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run Tests

Run the complete test suite:

```bash
python -m pytest -v
```

The latest verified test result is:

**26 passed**

## Repository Structure

```text
aero_twin/
├── docs/
│   └── mathematical_model.md
├── src/
│   ├── physics/
│   │   └── heat_equation.py
│   ├── models/
│   │   └── pinn_model.py
│   └── training/
│       ├── losses.py
│       └── sampling.py
├── tests/
│   ├── test_physics.py
│   ├── test_pinn_model.py
│   ├── test_training_losses.py
│   └── test_sampling.py
├── .gitignore
├── requirements.txt
└── README.md
```

The structure above describes the current core implementation. Additional files may be added as development progresses.

## Current Limitations

- The domain is a simplified unit cube, not an actual turbine blade geometry.
- Material properties are assumed constant and homogeneous.
- The current benchmark is simulation-based.
- No experimental turbine sensor validation is claimed.
- Synthetic data, if introduced, will be identified as synthetic.

AeroTwin is an evolving research and engineering prototype. Its predictions must be validated before any real-world operational use.
