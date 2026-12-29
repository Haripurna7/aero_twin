# Training reproducibility

The robustness runner accepts `--deterministic` to request deterministic
PyTorch kernels. On CUDA, it sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before
CUDA initialization when the variable is not already configured. Set it
explicitly in the shell before starting Python if another CUDA operation may
initialize the context first.

For PowerShell:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
.\.venv\Scripts\python.exe scripts\evaluate_robustness.py --deterministic
```

PyTorch may reject operations without a deterministic implementation.
Deterministic kernels improve repeatability on a fixed software and hardware
stack, but do not guarantee bitwise-identical results across PyTorch, CUDA, or
hardware versions. The default CPU execution path remains unchanged.
