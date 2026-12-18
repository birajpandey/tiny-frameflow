import pytest
import torch
from frameflow.model import MLPFlowModel


@pytest.fixture
def chains():
    torch.manual_seed(20)
    xt = torch.randn(4, 10, 3)
    t = torch.rand((4,))
    return xt, t


def test_flow_model_shape(chains):
    xt, t = chains
    chain_length = 10
    model = MLPFlowModel(chain_length, 128)
    model.eval()
    with torch.no_grad():
        vel = model(xt, t)

    assert vel.shape == xt.shape
