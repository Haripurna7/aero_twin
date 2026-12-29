
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.io_utils import ensure_paths_available, save_figure_exclusive

ROOT = Path(__file__).resolve().parents[1]

TIME_ANALYSIS_PATH = (
    ROOT / "results" / "evaluations" / "time_error_analysis.json"
)
SPATIAL_ANALYSIS_PATH = (
    ROOT / "results" / "evaluations" / "spatial_error_analysis.json"
)

OUTPUT_DIR = ROOT / "results" / "plots"

MODEL_NAMES = ["baseline", "experiment_C_adaptive"]
MODEL_LABELS = {
    "baseline": "Baseline",
    "experiment_C_adaptive": "Adaptive Experiment C",
}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file, parse_constant=_reject_json_constant)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid JSON structure in: {path}")

    return data


def _reject_json_constant(value):
    raise ValueError(f"Non-finite JSON value is not allowed: {value}")


def _validate_nonnegative_number(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def validate_models(data, path):
    models = data.get("models")

    if not isinstance(models, dict):
        raise ValueError(f"Missing or invalid 'models' in {path}")

    for model_name in MODEL_NAMES:
        if model_name not in models:
            raise ValueError(
                f"Missing model '{model_name}' in {path}"
            )
        if not isinstance(models[model_name], dict):
            raise ValueError(
                f"Invalid model record '{model_name}' in {path}"
            )

    return models


def plot_time_comparison(time_data):
    models = validate_models(time_data, TIME_ANALYSIS_PATH)
    reference_times = None

    for model_name in MODEL_NAMES:
        slices = models[model_name].get("time_slices")
        if not isinstance(slices, list) or not slices:
            raise ValueError(f"Missing time slices for {model_name}")
        times = []
        for item in slices:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid time slice for {model_name}")
            time = _validate_nonnegative_number(item.get("time"), "time")
            if time > 1:
                raise ValueError("Time points must lie within [0, 1].")
            _validate_nonnegative_number(item.get("mae"), "mae")
            _validate_nonnegative_number(item.get("rmse"), "rmse")
            times.append(time)
        if times != sorted(times) or len(set(times)) != len(times):
            raise ValueError(
                f"Time slices for {model_name} must be unique and ordered."
            )
        if reference_times is None:
            reference_times = times
        elif times != reference_times:
            raise ValueError("Model time slices must use the same time points.")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for model_name in MODEL_NAMES:
        slices = models[model_name].get("time_slices")

        if not isinstance(slices, list) or not slices:
            raise ValueError(
                f"Missing time slices for {model_name}"
            )

        for item in slices:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid time slice for {model_name}")
            _validate_nonnegative_number(item.get("time"), "time")
            _validate_nonnegative_number(item.get("mae"), "mae")
            _validate_nonnegative_number(item.get("rmse"), "rmse")
        times = [item["time"] for item in slices]
        if times != sorted(times) or len(set(times)) != len(times):
            raise ValueError(f"Time slices for {model_name} must be unique and ordered.")
        if any(time > 1 for time in times):
            raise ValueError("Time points must lie within [0, 1].")
        if reference_times is None:
            reference_times = times
        elif times != reference_times:
            raise ValueError("Model time slices must use the same time points.")
        mae = [item["mae"] for item in slices]
        rmse = [item["rmse"] for item in slices]

        axes[0].plot(
            times,
            mae,
            marker="o",
            label=MODEL_LABELS[model_name],
        )

        axes[1].plot(
            times,
            rmse,
            marker="o",
            label=MODEL_LABELS[model_name],
        )

    axes[0].set_title("Time-dependent Mean Absolute Error")
    axes[0].set_xlabel("Normalized Time (tau)")
    axes[0].set_ylabel("MAE")

    axes[1].set_title("Time-dependent Root Mean Squared Error")
    axes[1].set_xlabel("Normalized Time (tau)")
    axes[1].set_ylabel("RMSE")

    for ax in axes:
        ax.grid(True)
        ax.legend()
        ax.set_xlim(0, 1)

    fig.suptitle(
        "AeroTwin: Temporal Error Comparison",
        fontsize=15,
    )

    fig.tight_layout()

    output_path = OUTPUT_DIR / "time_error_comparison.png"
    save_figure_exclusive(fig, output_path, dpi=300)
    plt.close(fig)

    print("Time comparison saved:", output_path)


def build_spatial_grid(regions, regions_per_axis):
    if not isinstance(regions, list):
        raise TypeError("regions must be a list.")
    if (
        isinstance(regions_per_axis, bool)
        or not isinstance(regions_per_axis, int)
        or regions_per_axis <= 0
    ):
        raise ValueError("regions_per_axis must be a positive integer.")

    grid = np.full(
        (regions_per_axis, regions_per_axis),
        np.nan,
        dtype=float,
    )

    for region in regions:
        grid_index = region.get("grid_index")

        if (
            not isinstance(grid_index, list)
            or len(grid_index) != 3
        ):
            raise ValueError("Invalid spatial region grid_index")

        x_index, y_index, z_index = grid_index

        if not all(
            isinstance(index, int)
            and not isinstance(index, bool)
            and 0 <= index < regions_per_axis
            for index in grid_index
        ):
            raise ValueError("Spatial grid index is out of range")

        _validate_nonnegative_number(region.get("mae"), "regional MAE")

        if not np.isnan(grid[y_index, x_index]):
            region_name = region.get(
                "region_id",
                f"grid_index={grid_index}",
            )
            raise ValueError(
                f"Duplicate spatial region: {region_name}"
            )

        grid[y_index, x_index] = float(region["mae"])

    if np.isnan(grid).any():
        raise ValueError("Spatial grid contains missing regions")

    return grid


def validate_spatial_data(spatial_data):
    models = validate_models(spatial_data, SPATIAL_ANALYSIS_PATH)
    regions_per_axis = spatial_data.get("regions_per_axis")
    if (
        isinstance(regions_per_axis, bool)
        or not isinstance(regions_per_axis, int)
        or regions_per_axis <= 0
    ):
        raise ValueError("Invalid regions_per_axis")

    reference_times = spatial_data.get("time_points")
    if not isinstance(reference_times, list) or not reference_times:
        raise ValueError("Missing spatial time_points")
    validated_times = [
        _validate_nonnegative_number(tau, "spatial time")
        for tau in reference_times
    ]
    if any(tau > 1 for tau in validated_times):
        raise ValueError("Spatial time points must lie within [0, 1].")
    if len(set(validated_times)) != len(validated_times):
        raise ValueError("Spatial time_points must be unique.")

    for model_name in MODEL_NAMES:
        slices = models[model_name].get("time_slices")
        if not isinstance(slices, list):
            raise ValueError(f"Invalid spatial time slices for {model_name}")
        times = []
        for time_slice in slices:
            if not isinstance(time_slice, dict):
                raise ValueError(f"Invalid time slice for {model_name}")
            times.append(
                _validate_nonnegative_number(
                    time_slice.get("time"),
                    "spatial time",
                )
            )
        if times != validated_times:
            raise ValueError(
                f"Spatial time slices for {model_name} do not match "
                "time_points."
            )

        for time_slice in slices:
            regions = time_slice.get("regions")
            if (
                not isinstance(regions, list)
                or len(regions) != regions_per_axis ** 3
            ):
                raise ValueError(
                    f"Expected {regions_per_axis ** 3} regions for "
                    f"{model_name} at tau={time_slice['time']}."
                )
            regions_by_z = {z: [] for z in range(regions_per_axis)}
            for region in regions:
                if not isinstance(region, dict):
                    raise ValueError("Invalid spatial region record.")
                grid_index = region.get("grid_index")
                if (
                    not isinstance(grid_index, list)
                    or len(grid_index) != 3
                ):
                    raise ValueError("Invalid spatial region grid_index")
                z_index = grid_index[2]
                if (
                    isinstance(z_index, bool)
                    or not isinstance(z_index, int)
                    or not 0 <= z_index < regions_per_axis
                ):
                    raise ValueError("Spatial grid index is out of range")
                regions_by_z[z_index].append(region)
            for z_regions in regions_by_z.values():
                build_spatial_grid(z_regions, regions_per_axis)

    return models


def plot_spatial_heatmaps(spatial_data):
    models = validate_spatial_data(spatial_data)
    regions_per_axis = spatial_data["regions_per_axis"]
    reference_times = spatial_data["time_points"]

    for tau in reference_times:
        fig, axes = plt.subplots(
            2,
            regions_per_axis,
            figsize=(15, 9),
            squeeze=False,
            constrained_layout=True,
        )

        grids = {}

        for model_name in MODEL_NAMES:
            slices = models[model_name].get("time_slices", [])

            matching = [
                item for item in slices
                if item.get("time") == tau
            ]

            if len(matching) != 1:
                plt.close(fig)
                raise ValueError(
                    f"Expected one spatial slice for "
                    f"{model_name} at tau={tau}"
                )

            regions = matching[0].get("regions")

            if not isinstance(regions, list):
                plt.close(fig)
                raise ValueError("Invalid spatial regions")

            if len(regions) != regions_per_axis ** 3:
                plt.close(fig)
                raise ValueError(
                    f"Expected {regions_per_axis ** 3} regions "
                    f"for {model_name} at tau={tau}"
                )

            grids[model_name] = {}

            for region in regions:
                z_index = region["grid_index"][2]

                if z_index not in grids[model_name]:
                    grids[model_name][z_index] = []

                grids[model_name][z_index].append(region)

        all_values = [
            region["mae"]
            for model_name in MODEL_NAMES
            for z_regions in grids[model_name].values()
            for region in z_regions
        ]

        for value in all_values:
            _validate_nonnegative_number(value, "regional MAE")
        vmax = max(all_values)

        if vmax == 0:
            vmax = 1e-12

        image = None

        for row, model_name in enumerate(MODEL_NAMES):
            for z_index in range(regions_per_axis):
                regions = grids[model_name].get(z_index, [])

                grid = build_spatial_grid(
                    regions,
                    regions_per_axis,
                )

                ax = axes[row, z_index]

                image = ax.imshow(
                    grid,
                    origin="lower",
                    cmap="viridis",
                    vmin=0,
                    vmax=vmax,
                    interpolation="nearest",
                )

                ax.set_title(
                    f"{MODEL_LABELS[model_name]} | "
                    f"Z region {z_index}"
                )

                ax.set_xlabel("X region")
                ax.set_ylabel("Y region")

                ax.set_xticks(range(regions_per_axis))
                ax.set_yticks(range(regions_per_axis))

                for y in range(regions_per_axis):
                    for x in range(regions_per_axis):
                        ax.text(
                            x,
                            y,
                            f"{grid[y, x]:.3f}",
                            ha="center",
                            va="center",
                            color="white",
                            fontsize=8,
                        )

        fig.colorbar(
            image,
            ax=axes.ravel().tolist(),
            label="Regional MAE",
            shrink=0.85,
        )

        fig.suptitle(
            f"AeroTwin: Spatial MAE Distribution "
            f"at tau={tau}",
            fontsize=15,
        )

        output_path = (
            OUTPUT_DIR / f"spatial_mae_heatmap_tau_{tau:.1f}.png"
        )

        save_figure_exclusive(fig, output_path, dpi=300)
        plt.close(fig)

        print("Spatial heatmap saved:", output_path)


def plot_worst_region_comparison(spatial_data):
    models = validate_spatial_data(spatial_data)

    fig, ax = plt.subplots(figsize=(11, 6))

    for model_name in MODEL_NAMES:
        slices = models[model_name]["time_slices"]

        times = []
        worst_errors = []
        worst_regions = []

        for time_slice in slices:
            regions = time_slice["regions"]

            if not regions:
                plt.close(fig)
                raise ValueError("Empty spatial region list")

            _validate_nonnegative_number(time_slice.get("time"), "time")
            if time_slice["time"] > 1:
                plt.close(fig)
                raise ValueError("Time points must lie within [0, 1].")
            for region in regions:
                _validate_nonnegative_number(
                    region.get("mae"),
                    "regional MAE",
                )
            worst = max(
                regions,
                key=lambda region: region["mae"],
            )

            times.append(time_slice["time"])
            worst_errors.append(worst["mae"])
            worst_regions.append(worst["region_id"])

        ax.plot(
            times,
            worst_errors,
            marker="o",
            label=MODEL_LABELS[model_name],
        )

        for time, error, region_id in zip(
            times,
            worst_errors,
            worst_regions,
        ):
            ax.annotate(
                region_id,
                (time, error),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )

    ax.set_title("Worst Spatial Region Error Across Time")
    ax.set_xlabel("Normalized Time (tau)")
    ax.set_ylabel("Worst Regional MAE")
    ax.set_xlim(0, 1)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    output_path = OUTPUT_DIR / "worst_region_error_comparison.png"
    save_figure_exclusive(fig, output_path, dpi=300)
    plt.close(fig)

    print("Worst-region comparison saved:", output_path)


def main():
    print("Loading temporal evaluation...")
    time_data = load_json(TIME_ANALYSIS_PATH)

    print("Loading spatial evaluation...")
    spatial_data = load_json(SPATIAL_ANALYSIS_PATH)
    regions_per_axis = spatial_data.get("regions_per_axis")
    time_points = spatial_data.get("time_points")
    if not isinstance(time_points, list) or not time_points:
        raise ValueError("Missing spatial time_points")
    output_paths = [
        OUTPUT_DIR / "time_error_comparison.png",
        OUTPUT_DIR / "worst_region_error_comparison.png",
    ]
    output_paths.extend(
        OUTPUT_DIR / f"spatial_mae_heatmap_tau_{tau:.1f}.png"
        for tau in time_points
    )
    ensure_paths_available(output_paths)

    print("\nGenerating temporal comparison...")
    plot_time_comparison(time_data)

    print("\nGenerating spatial heatmaps...")
    plot_spatial_heatmaps(spatial_data)

    print("\nGenerating worst-region comparison...")
    plot_worst_region_comparison(spatial_data)

    print("\n========== ERROR VISUALIZATION COMPLETED ==========")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
