import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
import torch

from src.io_utils import (
    ensure_paths_available,
    save_figure_exclusive,
    save_json_exclusive,
    save_torch_exclusive,
)


def test_exclusive_json_save_rejects_non_finite_and_existing_output(tmp_path):
    path = tmp_path / "summary.json"
    with pytest.raises(ValueError):
        save_json_exclusive({"loss": float("nan")}, path)
    assert not path.exists()

    save_json_exclusive({"loss": 0.1}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"loss": 0.1}
    with pytest.raises(FileExistsError):
        save_json_exclusive({"loss": 0.2}, path)


def test_exclusive_tensor_save_rejects_existing_output(tmp_path):
    path = tmp_path / "weights.pt"
    save_torch_exclusive({"weight": torch.ones(2)}, path)
    with pytest.raises(FileExistsError):
        save_torch_exclusive({"weight": torch.zeros(2)}, path)


def test_ensure_paths_available_reports_existing_path(tmp_path):
    existing = tmp_path / "already-there"
    existing.write_text("unchanged", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already-there"):
        ensure_paths_available([tmp_path / "new", existing])


def test_exclusive_figure_save_produces_image_and_refuses_overwrite(
    tmp_path,
):
    path = tmp_path / "figure.png"
    figure, axis = plt.subplots()
    axis.plot([0, 1], [1, 0])
    try:
        save_figure_exclusive(figure, path, dpi=50)
        assert path.is_file() and path.stat().st_size > 0
        with pytest.raises(FileExistsError):
            save_figure_exclusive(figure, path, dpi=50)
    finally:
        plt.close(figure)
