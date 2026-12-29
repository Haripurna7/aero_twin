import io
import json
import os
import tempfile
from pathlib import Path

import torch


def ensure_paths_available(paths):
    existing = []
    for path in paths:
        candidate = Path(path)
        if candidate.exists():
            existing.append(candidate)
    if existing:
        formatted = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Refusing to overwrite existing output: {formatted}")


def _write_bytes_exclusive(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())

        os.link(temporary_path, path)
        return path
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def save_json_exclusive(data, path, indent=4):
    serialized = json.dumps(data, indent=indent, allow_nan=False)
    return _write_bytes_exclusive(
        (serialized + "\n").encode("utf-8"),
        path,
    )


def save_torch_exclusive(data, path):
    buffer = io.BytesIO()
    torch.save(data, buffer)
    return _write_bytes_exclusive(buffer.getvalue(), path)


def save_figure_exclusive(figure, path, **savefig_kwargs):
    path = Path(path)
    image = io.BytesIO()
    image_format = path.suffix.lstrip(".")
    if not image_format:
        raise ValueError("Figure output path must include a file extension.")
    figure.savefig(image, format=image_format, **savefig_kwargs)
    return _write_bytes_exclusive(image.getvalue(), path)
