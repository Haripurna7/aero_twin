
import pytest
import torch

from scripts.compare_models import (
    GRID_SIZE,
    BOUNDARY_TIMES,
    MODEL_CONFIGS,
    create_constraint_points,
    evaluate_constraints,
    extract_training_metadata,
    load_json,
)


class DummyModel(torch.nn.Module):
    def forward(self, points):
        return points[:, 0:1] + 0.1


def test_all_four_models_are_configured():
    assert set(MODEL_CONFIGS) == {
        "baseline",
        "experiment_A",
        "experiment_B",
        "experiment_C_adaptive",
    }


def test_initial_grid_has_expected_shape():
    initial, targets, boundaries = create_constraint_points(
        torch.device("cpu")
    )

    assert initial.shape == (GRID_SIZE ** 3, 4)
    assert targets.shape == (GRID_SIZE ** 3, 1)


def test_each_boundary_face_has_correct_number_of_points():
    _, _, boundaries = create_constraint_points(
        torch.device("cpu")
    )

    expected = len(BOUNDARY_TIMES) * GRID_SIZE ** 2

    assert len(boundaries) == 6

    for points in boundaries.values():
        assert points.shape == (expected, 4)


def test_boundary_faces_have_correct_fixed_coordinates():
    _, _, boundaries = create_constraint_points(
        torch.device("cpu")
    )

    expected_coordinates = {
        "x_zero": (0, 0.0),
        "x_one": (0, 1.0),
        "y_zero": (1, 0.0),
        "y_one": (1, 1.0),
        "z_zero": (2, 0.0),
        "z_one": (2, 1.0),
    }

    for name, (coordinate, value) in expected_coordinates.items():
        assert torch.all(
            boundaries[name][:, coordinate] == value
        )


def test_boundary_points_cover_all_evaluation_times():
    _, _, boundaries = create_constraint_points(
        torch.device("cpu")
    )

    expected_times = torch.tensor(BOUNDARY_TIMES)

    for points in boundaries.values():
        actual_times = torch.unique(points[:, 3])

        assert torch.allclose(actual_times, expected_times)


def test_constraint_evaluation_returns_all_six_faces():
    initial, targets, boundaries = create_constraint_points(
        torch.device("cpu")
    )

    result = evaluate_constraints(
        DummyModel(),
        initial,
        targets,
        boundaries,
    )

    assert "initial_condition" in result
    assert "boundary_all_faces_all_times" in result

    assert set(result["boundary_per_face_all_times"]) == set(
        boundaries.keys()
    )


def test_zero_reference_boundary_relative_l2_is_none():
    initial, targets, boundaries = create_constraint_points(
        torch.device("cpu")
    )

    result = evaluate_constraints(
        DummyModel(),
        initial,
        targets,
        boundaries,
    )

    assert (
        result["boundary_all_faces_all_times"]["relative_l2_error"]
        is None
    )


def test_adaptive_training_metadata_is_extracted():
    summary = {
        "training_seed": 42,
        "configuration": {
            "lambda_pde": 1.0,
            "lambda_ic": 1.0,
            "lambda_bc": 1.0,
        },
        "final_training_losses": {
            "total": 0.02,
            "data": 0.005,
            "pde": 0.001,
            "initial": 0.006,
            "boundary": 0.008,
            "validation": 0.006,
        },
    }

    weights, seed, metrics = extract_training_metadata(
        "experiment_C_adaptive",
        summary,
    )

    assert weights == {
        "pde": 1.0,
        "initial": 1.0,
        "boundary": 1.0,
    }

    assert seed == 42
    assert metrics["final_total_loss"] == 0.02
    assert metrics["final_validation_loss"] == 0.006


def test_training_metadata_rejects_non_finite_loss():
    summary = {
        "seed": 42,
        "final_total_loss": float("nan"),
        "final_data_loss": 0.0,
        "final_pde_loss": 0.0,
        "final_initial_loss": 0.0,
        "final_boundary_loss": 0.0,
        "final_validation_loss": 0.0,
    }

    with pytest.raises(ValueError, match="finite"):
        extract_training_metadata("baseline", summary)


def test_model_comparison_json_rejects_non_finite_constant(tmp_path):
    path = tmp_path / "comparison.json"
    path.write_text('{"metric": NaN}', encoding="utf-8")

    with pytest.raises(ValueError, match="Non-finite JSON"):
        load_json(path)
