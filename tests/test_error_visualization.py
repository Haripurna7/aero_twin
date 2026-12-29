
import json

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

from scripts import plot_error_analysis as visualization


@pytest.fixture
def time_data():
    return {
        "models": {
            "baseline": {
                "time_slices": [
                    {"time": 0.0, "mae": 0.06, "rmse": 0.08},
                    {"time": 0.5, "mae": 0.05, "rmse": 0.07},
                    {"time": 1.0, "mae": 0.04, "rmse": 0.06},
                ]
            },
            "experiment_C_adaptive": {
                "time_slices": [
                    {"time": 0.0, "mae": 0.07, "rmse": 0.09},
                    {"time": 0.5, "mae": 0.06, "rmse": 0.08},
                    {"time": 1.0, "mae": 0.05, "rmse": 0.07},
                ]
            },
        }
    }


@pytest.fixture
def spatial_data():
    models = {}

    for model_name, offset in [
        ("baseline", 0.0),
        ("experiment_C_adaptive", 0.01),
    ]:
        time_slices = []

        for tau in [0.0, 0.5, 1.0]:
            regions = []

            for x in range(2):
                for y in range(2):
                    for z in range(2):
                        regions.append({
                            "region_id": f"x{x}_y{y}_z{z}",
                            "grid_index": [x, y, z],
                            "mae": 0.05 + offset + x * 0.01
                            + y * 0.005 + z * 0.002,
                            "rmse": 0.07 + offset,
                        })

            time_slices.append({
                "time": tau,
                "regions": regions,
            })

        models[model_name] = {
            "time_slices": time_slices,
        }

    return {
        "regions_per_axis": 2,
        "time_points": [0.0, 0.5, 1.0],
        "models": models,
    }


def test_load_json_reads_valid_file(tmp_path):
    path = tmp_path / "evaluation.json"
    expected = {"project": "AeroTwin", "value": 42}

    path.write_text(
        json.dumps(expected),
        encoding="utf-8",
    )

    assert visualization.load_json(path) == expected


def test_load_json_rejects_missing_file(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        visualization.load_json(path)


def test_load_json_rejects_non_object_json(tmp_path):
    path = tmp_path / "invalid_structure.json"

    path.write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(ValueError):
        visualization.load_json(path)


def test_validate_models_accepts_both_models(time_data):
    models = visualization.validate_models(
        time_data,
        "test.json",
    )

    assert set(models) == {
        "baseline",
        "experiment_C_adaptive",
    }


def test_validate_models_rejects_missing_models():
    data = {"models": {"baseline": {}}}

    with pytest.raises(ValueError, match="experiment_C_adaptive"):
        visualization.validate_models(data, "test.json")


def test_build_spatial_grid_constructs_correct_grid():
    regions = [
        {"grid_index": [0, 0, 0], "mae": 0.1},
        {"grid_index": [1, 0, 0], "mae": 0.2},
        {"grid_index": [0, 1, 0], "mae": 0.3},
        {"grid_index": [1, 1, 0], "mae": 0.4},
    ]

    grid = visualization.build_spatial_grid(
        regions,
        regions_per_axis=2,
    )

    expected = np.array([
        [0.1, 0.2],
        [0.3, 0.4],
    ])

    np.testing.assert_allclose(grid, expected)


def test_build_spatial_grid_rejects_missing_region():
    regions = [
        {"grid_index": [0, 0, 0], "mae": 0.1},
        {"grid_index": [1, 0, 0], "mae": 0.2},
        {"grid_index": [0, 1, 0], "mae": 0.3},
    ]

    with pytest.raises(ValueError, match="missing regions"):
        visualization.build_spatial_grid(
            regions,
            regions_per_axis=2,
        )


def test_build_spatial_grid_rejects_duplicate_region():
    regions = [
        {"grid_index": [0, 0, 0], "mae": 0.1},
        {"grid_index": [0, 0, 0], "mae": 0.2},
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        visualization.build_spatial_grid(
            regions,
            regions_per_axis=2,
        )


def test_build_spatial_grid_rejects_out_of_range_index():
    regions = [
        {"grid_index": [2, 0, 0], "mae": 0.1},
    ]

    with pytest.raises(ValueError, match="out of range"):
        visualization.build_spatial_grid(
            regions,
            regions_per_axis=2,
        )


def test_plot_time_comparison_generates_figure(
    time_data,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        visualization,
        "OUTPUT_DIR",
        tmp_path,
    )

    visualization.plot_time_comparison(time_data)

    output = tmp_path / "time_error_comparison.png"

    assert output.exists()
    assert output.stat().st_size > 0


def test_plot_spatial_heatmaps_generates_all_figures(
    spatial_data,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        visualization,
        "OUTPUT_DIR",
        tmp_path,
    )

    visualization.plot_spatial_heatmaps(spatial_data)

    for tau in [0.0, 0.5, 1.0]:
        output = (
            tmp_path
            / f"spatial_mae_heatmap_tau_{tau:.1f}.png"
        )

        assert output.exists()
        assert output.stat().st_size > 0


def test_plot_spatial_heatmaps_rejects_missing_regions(
    spatial_data,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        visualization,
        "OUTPUT_DIR",
        tmp_path,
    )

    spatial_data["models"]["baseline"]["time_slices"][0][
        "regions"
    ].pop()

    with pytest.raises(ValueError, match="Expected"):
        visualization.plot_spatial_heatmaps(spatial_data)


def test_spatial_validation_rejects_non_finite_region_before_plotting(
    spatial_data,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(visualization, "OUTPUT_DIR", tmp_path)
    spatial_data["models"]["baseline"]["time_slices"][0]["regions"][0][
        "mae"
    ] = float("nan")

    with pytest.raises(ValueError, match="finite non-negative"):
        visualization.plot_spatial_heatmaps(spatial_data)

    assert list(tmp_path.iterdir()) == []


def test_spatial_heatmap_allows_zero_regional_error(spatial_data, tmp_path, monkeypatch):
    for model in spatial_data["models"].values():
        for time_slice in model["time_slices"]:
            for region in time_slice["regions"]:
                region["mae"] = 0.0
    monkeypatch.setattr(visualization, "OUTPUT_DIR", tmp_path)

    visualization.plot_spatial_heatmaps(spatial_data)

    assert (
        tmp_path / "spatial_mae_heatmap_tau_0.0.png"
    ).is_file()


def test_plot_worst_region_comparison_generates_figure(
    spatial_data,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        visualization,
        "OUTPUT_DIR",
        tmp_path,
    )

    visualization.plot_worst_region_comparison(spatial_data)

    output = tmp_path / "worst_region_error_comparison.png"

    assert output.exists()
    assert output.stat().st_size > 0


def test_plot_time_comparison_rejects_empty_time_slices(
    time_data,
):
    time_data["models"]["baseline"]["time_slices"] = []

    with pytest.raises(ValueError, match="time slices"):
        visualization.plot_time_comparison(time_data)


def test_plot_time_comparison_rejects_non_finite_metric(time_data):
    time_data["models"]["baseline"]["time_slices"][0]["mae"] = float("nan")

    with pytest.raises(ValueError, match="finite non-negative"):
        visualization.plot_time_comparison(time_data)


def test_plot_time_comparison_requires_matching_time_points(time_data):
    time_data["models"]["experiment_C_adaptive"]["time_slices"].pop()

    with pytest.raises(ValueError, match="same time points"):
        visualization.plot_time_comparison(time_data)


def test_spatial_heatmap_supports_perfect_zero_error(spatial_data, tmp_path, monkeypatch):
    for model in spatial_data["models"].values():
        for time_slice in model["time_slices"]:
            for region in time_slice["regions"]:
                region["mae"] = 0.0
    monkeypatch.setattr(visualization, "OUTPUT_DIR", tmp_path)

    visualization.plot_spatial_heatmaps(spatial_data)

    for tau in [0.0, 0.5, 1.0]:
        assert (
            tmp_path / f"spatial_mae_heatmap_tau_{tau:.1f}.png"
        ).is_file()
