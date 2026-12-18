import pytest
import torch
from frameflow.interpolant import interpolant


@pytest.fixture
def chains():
    torch.manual_seed(3)
    x0 = torch.randn(size=(4, 10, 3))
    x1 = torch.randn(size=(4, 10, 3))
    return x0, x1


def test_interpolant_shapes(chains):
    x0, x1 = chains
    t = torch.rand(size=(4,))

    pos, vel = interpolant(x0, x1, t)
    assert pos.shape == x1.shape
    assert vel.shape == x1.shape


def test_interpolant_endpoints(chains):
    x0, x1 = chains
    t0 = torch.zeros(size=(4,))
    t1 = torch.ones(size=(4,))

    pos_0, vel_0 = interpolant(x0, x1, t0)
    pos_1, vel_1 = interpolant(x0, x1, t1)

    assert torch.allclose(pos_0, x0, atol=1e-4)
    assert torch.allclose(pos_1, x1, atol=1e-4)
    assert torch.allclose(vel_0, x1 - x0, atol=1e-4)
    assert torch.allclose(vel_1, x1 - x0, atol=1e-4)


def test_interpolant_midpoint(chains):
    x0, x1 = chains
    t = torch.full(size=(4,), fill_value=0.5)

    pos, vel = interpolant(x0, x1, t)

    assert torch.allclose(pos, (x1 + x0) * 0.5, atol=1e-4)
    assert torch.allclose(vel, x1 - x0, atol=1e-4)


def test_interpolant_mixed_t(chains):
    x0, x1 = chains
    t = torch.tensor([0.0, 1.0, 0.0, 1.0])

    pos, _ = interpolant(x0, x1, t)
    assert torch.allclose(pos[0], x0[0])
    assert torch.allclose(pos[1], x1[1])
