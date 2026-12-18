import pytest
import torch

from frameflow.model import MLPFlowModel
from frameflow.loss import fm_loss


@pytest.fixture
def inputs():
    torch.manual_seed(20)
    B = 4
    N = 10
    x1 = torch.randn(B, N, 3)
    model = MLPFlowModel(N, 128)
    return x1, model


@torch.no_grad()
def test_fm_loss_shape(inputs):
    x1, model = inputs
    model.eval()
    loss = fm_loss(model, x1)
    assert loss.shape == ()
    assert torch.isfinite(loss)


def test_fm_loss_decreases(inputs):
    x1, model = inputs
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    torch.manual_seed(10)
    start = fm_loss(model, x1).item()

    for _ in range(100):
        loss = fm_loss(model, x1)

        # backpropagate
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    torch.manual_seed(10)
    end = fm_loss(model, x1).item()
    assert end < start
