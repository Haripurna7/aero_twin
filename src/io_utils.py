import io
import json
from pathlib import Path

import torch


def ensure_paths_available(paths):
    existing = [Path(path) for path in paths if Path(path).exists()]
    if existing:
        formatted = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Refusing to overwrite existing output: {formatted}")


def save_json_exclusive(data, path, indent=4):
    path = Path(path)
    serialized = json.dumps(data, indent=indent, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(serialized)
        file.write("\n")
    return path


def save_torch_exclusive(data, path):
    path = Path(path)
    buffer = io.BytesIO()
    torch.save(data, buffer)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        file.write(buffer.getvalue())
    return path


def save_figure_exclusive(figure, path, **savefig_kwargs):
    path = Path(path)
    image = io.BytesIO()
    image_format = path.suffix.lstrip(".")
    if not image_format:
        raise ValueError("Figure output path must include a file extension.")
    figure.savefig(image, format=image_format, **savefig_kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        file.write(image.getvalue())
    return path
