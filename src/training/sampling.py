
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
    """
    Generate random interior points (X, Y, Z, tau).

    All coordinates and normalized time lie in [0, 1].
    """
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
    """
    Generate random spatial points at normalized time tau = 0.
    """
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
    """
    Generate points on the six faces of the unit cube.

    Face assignments are balanced, so when n_points >= 6,
    every face receives at least one point.

    Normalized time tau is sampled uniformly from [0, 1].
    """
    _validate_sample_count(n_points)
    _validate_dtype(dtype)

    points = torch.rand(
        (n_points, 4),
        device=device,
        dtype=dtype,
        generator=generator,
    )

    # Assign points evenly across the six spatial faces.
    face_ids = torch.arange(n_points, device=device) % 6

    # Shuffle assignments so face order is not predictable.
    permutation = torch.randperm(
        n_points,
        device=device,
        generator=generator,
    )
    face_ids = face_ids[permutation]

    # Each face corresponds to one axis and one side:
    # 0 -> X=0, 1 -> X=1
    # 2 -> Y=0, 3 -> Y=1
    # 4 -> Z=0, 5 -> Z=1
    axes = face_ids // 2
    sides = (face_ids % 2).to(dtype=dtype)

    rows = torch.arange(n_points, device=device)

    points[rows, axes] = sides

    return points
