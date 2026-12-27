# AeroTwin: Physics-Informed Neural Network for Transient Heat Conduction

AeroTwin is a **Physics-Informed Neural Network (PINN)-based thermal digital twin prototype** designed to model transient heat conduction in a three-dimensional homogeneous solid.

The project combines classical heat-transfer physics, deep learning, synthetic data generation, and numerical evaluation to predict temperature evolution while incorporating governing physical constraints into the training process.

---

## 1. Project Overview

Traditional deep learning models learn relationships from available training data. However, they may produce predictions that do not satisfy the underlying physical laws.

AeroTwin addresses this limitation by integrating the heat equation into a neural network training framework.

The model learns from two sources:

- **Data-driven learning:** Supervised learning using analytically generated temperature data.
- **Physics-informed learning:** Minimizing violations of the governing heat equation, initial conditions, and boundary conditions.

The current implementation focuses on a simplified three-dimensional cube and serves as a foundation for more advanced thermal modeling and digital twin capabilities.

## 2. Objectives

- Develop a configurable Physics-Informed Neural Network using PyTorch.
- Implement the transient three-dimensional heat conduction equation.
- Generate synthetic thermal datasets using an analytical solution.
- Incorporate PDE, initial-condition, and boundary-condition losses.
- Train and evaluate the model using reproducible experiments.
- Compare PINN predictions against an analytical reference solution.
- Analyze model performance through evaluation metrics and visualizations.
- Investigate the effect of different physics-loss weights.

## 3. Mathematical Model

### Governing heat equation

The dimensional heat conduction equation is:

\[
\rho c_p \frac{\partial T}{\partial t}
=
k\nabla^2T+Q
\]

Where:

- \(\rho\): Material density
- \(c_p\): Specific heat capacity
- \(k\): Thermal conductivity
- \(T\): Temperature
- \(t\): Time
- \(Q\): Volumetric heat generation

The current implementation uses a dimensionless formulation:

\[
u_\tau-D\nabla^2u-S=0
\]

Where:

- \(u\): Dimensionless temperature
- \(\tau\): Dimensionless time
- \(D\): Dimensionless thermal diffusion coefficient
- \(S\): Dimensionless heat source

For the current benchmark, the heat source is zero:

\[
u_\tau-D\nabla^2u=0
\]

### Initial condition

The initial temperature distribution is:

\[
u(X,Y,Z,0)
=
\sin(\pi X)\sin(\pi Y)\sin(\pi Z)
\]

### Boundary conditions

The temperature is maintained at the reference temperature on all six cube faces. In dimensionless form:

\[
u=0
\]

On:

\[
X,Y,Z\in\{0,1\}
\]

### Analytical reference solution

The analytical solution used to generate the synthetic dataset and evaluate predictions is:

\[
u(X,Y,Z,\tau)
=
\sin(\pi X)\sin(\pi Y)\sin(\pi Z)
e^{-3\pi^2D\tau}
\]

Physical temperature is recovered using:

\[
T=T_{\mathrm{ref}}+\Delta T\,u
\]

This analytical solution provides a known reference for model training and evaluation.

## 4. Physical Parameters

The current simulation uses illustrative material and scaling parameters.

| Parameter | Value |
|---|---:|
| Density (\(\rho\)) | 4430 kg/m³ |
| Specific heat (\(c_p\)) | 560 J/(kg·K) |
| Thermal conductivity (\(k\)) | 7.5 W/(m·K) |
| Characteristic length | 0.01 m |
| Characteristic time | 0.1 s |
| Temperature scale | 100 K |
| Reference temperature | 300 K |
| Heat source (\(Q\)) | 0 W/m³ |
| Diffusion coefficient (\(D\)) | 0.0030232183 |

The dimensionless diffusion coefficient is calculated as:

\[
D=\frac{k\,t_c}{\rho c_p L_c^2}
\]

These parameters are simulation assumptions and are not experimentally measured turbine operating conditions.

## 5. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Numerical computation | NumPy |
| Data processing | Pandas |
| Visualization | Matplotlib |
| Testing | Pytest |
| Development environment | VS Code |
| Version control | Git and GitHub |

## 6. System Architecture

The project follows a modular architecture separating physical modeling, neural network implementation, training, data generation, and evaluation.

```text
Input Coordinates (X, Y, Z, tau)
              |
              v
       PINN Neural Network
              |
              v
    Predicted Temperature (u)
              |
       +------+------+
       |             |
       v             v
  Data Loss      Physics Loss
       |             |
       |       +-----+------+
       |       |     |      |
       |       v     v      v
       |      PDE    IC     BC
       |       Loss  Loss   Loss
       |       |     |      |
       +-------+-----+------+
              |
              v
       Total Training Loss
              |
              v
       Optimizer Update
              |
              v
        Trained PINN
              |
              v
       Model Evaluation
              |
              v
       Metrics and Plots
```

## 7. PINN Model

The neural network is implemented using PyTorch.

**Architecture:**

- Input layer: 4 features (X, Y, Z, tau)
- Hidden layers: 4 fully connected layers
- Hidden neurons: 64 per layer
- Activation function: Tanh
- Output layer: 1 dimensionless temperature value
- Weight initialization: Xavier initialization

The network learns the mapping:

\[
f_\theta(X,Y,Z,\tau)\rightarrow u
\]

Automatic differentiation is used to calculate the derivatives required by the governing PDE.

## 8. Physics-Informed Training

The training process combines supervised data loss with physics-based losses.

### Data loss

\[
L_{\mathrm{data}}
=
\frac{1}{N}\sum_{i=1}^{N}
(u_{\mathrm{pred}}-u_{\mathrm{true}})^2
\]

### PDE loss

\[
L_{\mathrm{PDE}}
=
\frac{1}{N_f}\sum_{i=1}^{N_f}
\left(u_\tau-D\nabla^2u\right)^2
\]

### Initial-condition loss

\[
L_{\mathrm{IC}}
=
\frac{1}{N_0}\sum_{i=1}^{N_0}
(u_{\mathrm{pred}}-u_{\mathrm{initial}})^2
\]

### Boundary-condition loss

\[
L_{\mathrm{BC}}
=
\frac{1}{N_b}\sum_{i=1}^{N_b}
u_{\mathrm{pred}}^2
\]

### Total loss

\[
L_{\mathrm{total}}
=
L_{\mathrm{data}}
+\lambda_fL_{\mathrm{PDE}}
+\lambda_0L_{\mathrm{IC}}
+\lambda_bL_{\mathrm{BC}}
\]

The physics-loss weights are configurable, allowing experiments with different constraint strengths.

The training pipeline includes:

- Training and validation data splitting.
- Reproducible random seeds.
- Mini-batch supervised training.
- Collocation-point sampling.
- Initial and boundary point sampling.
- Adam optimizer.
- Training and validation loss tracking.
- Input and configuration validation.

## 9. Dataset Generation

The current dataset is synthetically generated using the analytical heat-equation solution.

**Dataset configuration:**

| Property | Value |
|---|---:|
| Number of samples | 10,000 |
| Input features | 4 |
| Output features | 1 |
| Training samples | 8,000 |
| Validation samples | 2,000 |
| Random seed | 42 |

Input features:

- X: Normalized spatial coordinate
- Y: Normalized spatial coordinate
- Z: Normalized spatial coordinate
- tau: Normalized time coordinate

Target:

- Dimensionless temperature \(u\)

Dataset location:

```text
results/datasets/thermal_dataset.pt
```

The dataset generator supports configurable sample counts, random seeds, and diffusion coefficients.

## 10. Baseline Training and Evaluation

The baseline model was trained for 500 epochs using the following configuration:

| Parameter | Value |
|---|---:|
| Epochs | 500 |
| Dataset samples | 10,000 |
| Training samples | 8,000 |
| Validation samples | 2,000 |
| Training seed | 42 |
| Device | CPU |
| Learning rate | 0.001 |
| PDE loss weight | 1.0 |
| Initial loss weight | 1.0 |
| Boundary loss weight | 1.0 |

### Training results

| Metric | Final value |
|---|---:|
| Total training loss | 0.019914 |
| Data loss | 0.004770 |
| PDE loss | 0.000333 |
| Initial-condition loss | 0.005916 |
| Boundary-condition loss | 0.008896 |
| Validation loss | 0.005167 |

### Independent evaluation

The trained model was evaluated on a separate dataset containing 5,000 samples, generated using seed 2026.

The analytical heat-equation solution was used as the reference.

| Evaluation metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 0.059088 |
| Root Mean Squared Error (RMSE) | 0.073658 |
| Maximum Absolute Error | 0.304857 |
| Relative L2 Error | 0.213097 |

These metrics measure errors in dimensionless temperature \(u\).

Using the current 100 K temperature scale, the MAE and RMSE correspond approximately to 5.91 K and 7.37 K, respectively.

These are synthetic benchmark results, not experimental validation.

## 11. Prediction Analysis

The trained PINN was compared against the analytical solution at different dimensionless time values.

The comparison was performed on the XY plane at:

\[
Z=0.5
\]

Time values:

\[
\tau\in\{0.1,0.5,1.0\}
\]

### Prediction metrics

| Time (\(\tau\)) | MAE | RMSE | Maximum Error |
|---|---:|---:|---:|
| 0.1 | 0.079145 | 0.096056 | 0.200339 |
| 0.5 | 0.072735 | 0.087631 | 0.182981 |
| 1.0 | 0.066170 | 0.079416 | 0.164240 |

The absolute errors decrease across these time points. This is consistent with the decay in analytical temperature amplitude over time; it does not by itself demonstrate improved relative accuracy.

## 12. Physics Constraint Diagnostics

The baseline model was evaluated against the initial condition and the six spatial boundary faces.

### Diagnostic results

| Constraint | MAE | RMSE | Maximum Error |
|---|---:|---:|---:|
| Initial condition | 0.063125 | 0.079916 | 0.428538 |
| X = 0 | 0.074632 | 0.101546 | 0.428538 |
| X = 1 | 0.079416 | 0.096455 | 0.353308 |
| Y = 0 | 0.086730 | 0.111909 | 0.428538 |
| Y = 1 | 0.064754 | 0.081929 | 0.353308 |
| Z = 0 | 0.071675 | 0.091129 | 0.428538 |
| Z = 1 | 0.056770 | 0.079649 | 0.353308 |

The current diagnostic evaluates the initial condition and boundary faces at the initial time.

The results show that the network approximates the imposed constraints but does not satisfy them exactly. The Y = 0 face has the highest boundary RMSE in this diagnostic.

Further work is required to improve constraint satisfaction across the full time domain.

## 13. Loss Weight Experiments

Two controlled experiments were conducted to study the effect of increasing initial-condition and boundary-condition loss weights.

Both experiments used:

- 500 training epochs.
- The same synthetic dataset.
- Training seed 42.
- An independent evaluation dataset of 5,000 samples.
- Evaluation seed 2026.

### Experiment configurations

| Configuration | PDE weight | IC weight | BC weight |
|---|---:|---:|---:|
| Baseline | 1 | 1 | 1 |
| Experiment A | 1 | 5 | 5 |
| Experiment B | 1 | 10 | 10 |

### Independent evaluation comparison

| Model | MAE | RMSE | Relative L2 Error |
|---|---:|---:|---:|
| Baseline | 0.059088 | 0.073658 | 0.213097 |
| Experiment A | 0.073613 | 0.090839 | 0.262802 |
| Experiment B | 0.081765 | 0.102979 | 0.297923 |

### Observation

Increasing the initial-condition and boundary-condition weights did not improve overall prediction accuracy in these experiments.

The baseline configuration achieved the lowest independent evaluation MAE and RMSE.

Therefore, the current baseline weights of 1, 1, and 1 are retained as the reference configuration.

This result does not establish that higher constraint weights are universally worse. Further experiments involving adaptive loss weighting, sampling strategies, and training configurations are required.

## 14. Project Structure

```text
aero_twin/
|
|-- src/
|   |-- data/
|   |   |-- analytical_solution.py
|   |   |-- data_generator.py
|   |
|   |-- evaluation/
|   |   |-- metrics.py
|   |
|   |-- models/
|   |   |-- pinn_model.py
|   |
|   |-- physics/
|   |   |-- heat_equation.py
|   |
|   |-- training/
|       |-- losses.py
|       |-- sampling.py
|       |-- trainer.py
|
|-- scripts/
|   |-- train_baseline.py
|   |-- evaluate_baseline.py
|   |-- diagnose_constraints.py
|   |-- plot_predictions.py
|   |-- plot_training_history.py
|   |-- run_loss_experiments.py
|
|-- tests/
|
|-- docs/
|   |-- mathematical_model.md
|
|-- results/
|   |-- datasets/
|   |   |-- thermal_dataset.pt
|   |
|   |-- models/
|   |   |-- baseline/
|   |       |-- pinn_model.pth
|   |       |-- training_history.pt
|   |
|   |-- evaluations/
|   |   |-- baseline/
|   |   |   |-- training_summary.json
|   |   |   |-- evaluation_metrics.json
|   |   |   |-- constraint_diagnostics.json
|   |   |
|   |   |-- experiments/
|   |       |-- experiment_comparison.json
|   |
|   |-- experiments/
|   |   |-- experiment_A/
|   |   |-- experiment_B/
|   |
|   |-- plots/
|       |-- training_validation_loss.png
|       |-- physics_constraint_losses.png
|       |-- prediction_comparison.png
|       |-- prediction_metrics.json
|
|-- README.md
|-- .gitignore
```

Generated datasets, model checkpoints, and plots are stored locally under `results/`. Large binary artifacts and image files are excluded from Git by the current `.gitignore` configuration. Evaluation JSON reports can be version-controlled.

## 15. Installation and Setup

### Clone the repository

```bash
git clone https://github.com/Haripurna7/aero_twin.git
cd aero_twin
```

### Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

Install the required packages:

```bash
pip install torch numpy pandas matplotlib pytest
```

### Run tests

```bash
python -m pytest tests -v
```

The test suite covers the implemented physics, neural network, sampling, losses, analytical solution, dataset generation, and training components.

## 16. Running the Project

Run the scripts from the project root.

### Generate the synthetic dataset

```powershell
python -c "from src.data.data_generator import generate_analytical_dataset, save_dataset; from pathlib import Path; p, t = generate_analytical_dataset(n_samples=10000, seed=42); save_dataset(p, t, Path('results/datasets/thermal_dataset.pt'))"
```

### Train the baseline model

```powershell
python .\scripts\train_baseline.py
```

### Evaluate the trained model

```powershell
python .\scripts\evaluate_baseline.py
```

### Run constraint diagnostics

```powershell
python .\scripts\diagnose_constraints.py
```

### Generate training plots

```powershell
python .\scripts\plot_training_history.py
```

### Generate prediction comparisons

```powershell
python .\scripts\plot_predictions.py
```

### Run loss weight experiments

```powershell
python .\scripts\run_loss_experiments.py
```

## 17. Current Limitations

- The current implementation models a simplified homogeneous 3D cube.
- The dataset is synthetically generated using an analytical solution.
- The current benchmark assumes zero internal heat generation.
- The model has not been validated against real-world sensor measurements.
- Material properties are illustrative assumptions.
- Constraint satisfaction is approximate rather than exact.
- The current implementation does not yet include inverse thermal-property estimation.
- The current implementation does not yet include a real-time interactive digital twin dashboard.
- Independent numerical solver benchmarking is still pending.

## 18. Future Enhancements

The next development stages will focus on:

1. **Inverse thermal-property estimation:** Estimate unknown thermal properties using simulated sparse sensor observations.
2. **Noise robustness:** Study model performance under noisy temperature measurements.
3. **Numerical solver benchmarking:** Compare PINN predictions against an independent numerical heat-equation solver.
4. **Improved constraint enforcement:** Investigate adaptive loss weighting and more effective sampling strategies.
5. **Interactive visualization:** Develop a dashboard to explore spatial and temporal temperature predictions.
6. **Model validation:** Extend evaluation to more realistic thermal scenarios and, where available, external reference data.

## 19. Expected Outcome

AeroTwin aims to establish a modular physics-informed machine learning framework for transient thermal modeling.

The completed prototype will combine:

- Governing heat-transfer physics.
- Deep learning-based temperature prediction.
- Synthetic and simulated sensor data.
- Thermal-property estimation.
- Numerical benchmarking.
- Interactive visualization.

The long-term goal is to demonstrate how physics-informed machine learning can support interpretable and physically consistent thermal digital twin applications.

---

## 20. Repository

**GitHub:** https://github.com/Haripurna7/aero_twin

**Project:** AeroTwin – PINN-Based Transient Heat Conduction Modeling

**Primary Framework:** PyTorch

**Project Category:** Data Science | Machine Learning | Scientific Computing | Physics-Informed Neural Networks