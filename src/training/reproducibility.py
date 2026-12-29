import os
from contextlib import contextmanager

import torch


_CUBLAS_WORKSPACE_OPTIONS = {":4096:8", ":16:8"}


@contextmanager
def deterministic_execution(device, enabled):
    """Temporarily enable deterministic PyTorch kernels when requested.

    CUDA bitwise reproducibility can still vary across PyTorch, CUDA, and
    hardware versions. CUDA matmul requires CUBLAS_WORKSPACE_CONFIG to be set
    before the CUDA context is initialized.
    """
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a boolean.")

    device = torch.device(device)
    if not enabled:
        yield
        return

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")
        workspace_config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if workspace_config not in _CUBLAS_WORKSPACE_OPTIONS:
            if torch.cuda.is_initialized():
                raise RuntimeError(
                    "Deterministic CUDA execution requires "
                    "CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8 before "
                    "the CUDA context is initialized."
                )
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = (
        torch.is_deterministic_algorithms_warn_only_enabled()
    )
    previous_cudnn_deterministic = torch.backends.cudnn.deterministic
    previous_cudnn_benchmark = torch.backends.cudnn.benchmark

    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    try:
        yield
    finally:
        torch.use_deterministic_algorithms(
            previous_deterministic,
            warn_only=previous_warn_only,
        )
        torch.backends.cudnn.deterministic = previous_cudnn_deterministic
        torch.backends.cudnn.benchmark = previous_cudnn_benchmark
