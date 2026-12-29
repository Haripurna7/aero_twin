
import torch


def _validate_sample_count(n_points):
    if isinstance(n_points, bool) or not isinstance(n_points, int):
        raise TypeError("n_points must be a positive integer.")

    if n_points <= 0:
        raise ValueError("n_points must be greater than zero.")


def _validate_dtype(dtype):
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise TypeError("dtype must be a floating-point torch dtype.")


def sample_collocation_points(
    n_points,
    device=None,
    dtype=torch.float32,
    generator=None,
):
    """Generate random interior points (X, Y, Z, tau)."""
    _validate_sample_count(n_points)
    _validate_dtype(dtype)

    return torch.rand(
        (n_points, 4),
        device=device,
        dtype=dtype,
        generator=generator,
    )


def sample_initial_points(
    n_points,
    device=None,
    dtype=torch.float32,
    generator=None,
):
    """Generate random spatial points at normalized time tau = 0."""
    _validate_sample_count(n_points)
    _validate_dtype(dtype)

    points = torch.rand(
        (n_points, 4),
        device=device,
        dtype=dtype,
        generator=generator,
    )

    points[:, 3] = 0.0
    return points


def sample_boundary_points(
    n_points,
    device=None,
    dtype=torch.float32,
    generator=None,
):
    """Generate balanced points on the six faces of the unit cube."""
    _validate_sample_count(n_points)
    _validate_dtype(dtype)

    points = torch.rand(
        (n_points, 4),
        device=device,
        dtype=dtype,
        generator=generator,
    )

    face_ids = torch.arange(n_points, device=device) % 6

    permutation = torch.randperm(
        n_points,
        device=device,
        generator=generator,
    )
    face_ids = face_ids[permutation]

    axes = face_ids // 2
    sides = (face_ids % 2).to(dtype=dtype)

    rows = torch.arange(n_points, device=device)
    points[rows, axes] = sides

    return points


def select_residual_based_points(
    candidate_points,
    residuals,
    n_points,
    adaptive_fraction=0.75,
    generator=None,
):
    """
    Select high-residual points plus non-overlapping random exploration points.

    The adaptive points are selected using the largest absolute PDE residuals.
    Exploration points are sampled from the remaining candidate pool.
    """
    _validate_sample_count(n_points)

    if not isinstance(candidate_points, torch.Tensor):
        raise TypeError("candidate_points must be a PyTorch tensor.")

    if not isinstance(residuals, torch.Tensor):
        raise TypeError("residuals must be a PyTorch tensor.")

    if candidate_points.ndim != 2 or candidate_points.shape[1] != 4:
        raise ValueError("candidate_points must have shape (N, 4).")

    if candidate_points.shape[0] == 0:
        raise ValueError("candidate_points cannot be empty.")
    if not candidate_points.is_floating_point():
        raise TypeError("candidate_points must have a floating-point dtype.")

    if residuals.numel() != candidate_points.shape[0]:
        raise ValueError(
            "There must be exactly one residual value per candidate point."
        )
    if not residuals.is_floating_point():
        raise TypeError("residuals must have a floating-point dtype.")
    if residuals.device != candidate_points.device:
        raise ValueError("candidate_points and residuals must share a device.")

    if not torch.isfinite(candidate_points).all():
        raise ValueError("candidate_points contains non-finite values.")

    if not torch.isfinite(residuals).all():
        raise ValueError("residuals contains non-finite values.")

    if not torch.all((candidate_points >= 0) & (candidate_points <= 1)):
        raise ValueError("All candidate coordinates must lie in [0, 1].")

    if (
        isinstance(adaptive_fraction, bool)
        or not isinstance(adaptive_fraction, (int, float))
        or not 0 <= adaptive_fraction <= 1
    ):
        raise ValueError("adaptive_fraction must be between 0 and 1.")

    n_candidates = candidate_points.shape[0]

    if n_candidates < n_points:
        raise ValueError(
            "Candidate pool must contain at least n_points candidates."
        )

    n_adaptive = int(n_points * adaptive_fraction)
    n_exploration = n_points - n_adaptive

    scores = residuals.detach().reshape(-1).abs()

    if n_adaptive > 0:
        adaptive_indices = torch.topk(
            scores,
            k=n_adaptive,
            largest=True,
        ).indices

        adaptive_points = candidate_points[adaptive_indices]
    else:
        adaptive_indices = torch.empty(
            0,
            dtype=torch.long,
            device=candidate_points.device,
        )
        adaptive_points = candidate_points[:0]

    if n_exploration > 0:
        available_mask = torch.ones(
            n_candidates,
            dtype=torch.bool,
            device=candidate_points.device,
        )

        available_mask[adaptive_indices] = False

        available_indices = torch.nonzero(
            available_mask,
            as_tuple=True,
        )[0]

        random_order = torch.randperm(
            available_indices.numel(),
            device=candidate_points.device,
            generator=generator,
        )

        exploration_indices = available_indices[
            random_order[:n_exploration]
        ]

        exploration_points = candidate_points[exploration_indices]
    else:
        exploration_points = candidate_points[:0]

    return torch.cat(
        [adaptive_points, exploration_points],
        dim=0,
    )
