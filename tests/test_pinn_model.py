
import torch
import pytest

from src.models.pinn_model import PINN


def test_pinn_output_shape():
    model = PINN()

    points = torch.rand(32, 4)
    output = model(points)

    assert output.shape == (32, 1)


def test_pinn_supports_custom_architecture():
    model = PINN(hidden_layers=(32, 32, 16))

    points = torch.rand(10, 4)
    output = model(points)

    assert output.shape == (10, 1)


def test_pinn_supports_backpropagation():
    model = PINN()

    points = torch.rand(20, 4)
    output = model(points)

    loss = torch.mean(output ** 2)
    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None


def test_pinn_rejects_invalid_input_shape():
    model = PINN()

    with pytest.raises(ValueError):
        model(torch.rand(10, 3))


def test_pinn_rejects_invalid_hidden_layers():
    with pytest.raises(ValueError):
        PINN(hidden_layers=(64, 0, 32))


def test_pinn_supports_configured_input_and_output_dimensions():
    model = PINN(input_dim=5, output_dim=2, hidden_layers=(8,))

    assert model(torch.rand(3, 5)).shape == (3, 2)


@pytest.mark.parametrize(
    "hidden_layers,error",
    [
        ((8, 2.5), TypeError),
        ((8, True), TypeError),
        ((), ValueError),
    ],
)
def test_pinn_rejects_invalid_hidden_layer_definitions(hidden_layers, error):
    with pytest.raises(error):
        PINN(hidden_layers=hidden_layers)
