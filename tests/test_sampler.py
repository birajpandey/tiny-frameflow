import pytest
import torch
import torch.nn as nn
from frameflow.model import MLPFlowModel
from frameflow.sampler import euler_sampler


@pytest.fixture()
def inputs():
    chain_length = 10
    model = MLPFlowModel(chain_length, 128)
    return model, chain_length


def test_sampler_shape(inputs):
    torch.manual_seed(10)
    model, chain_length = inputs
    n_steps = 10
    N = 100

    samples = euler_sampler(model, chain_length, N, n_steps)
    assert samples.shape == (N, chain_length, 3)


class OnesModel(nn.Module):
    def __init__(self):
        super().__init__()
        # throwaway parameter so the sampler can read the device
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x, t):
        return torch.ones_like(x)


def test_sampler_constant_velocity():
    model = OnesModel()
    n_samples, dim, n_steps = 8, 2, 10

    torch.manual_seed(0)
    noise = torch.randn(n_samples, dim, 3)

    torch.manual_seed(0)  # rewind
    out = euler_sampler(model, dim, n_samples, n_steps)

    assert torch.allclose(out, noise + 1.0, atol=1e-5)


class OnesTModel(nn.Module):
    def __init__(self):
        super().__init__()
        # throwaway parameter so the sampler can read the device
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x, t):
        t = t.view(-1, 1, 1)
        return torch.ones_like(x) * t


def test_sampler_time_steps():
    model = OnesTModel()
    n_samples, dim, n_steps = 8, 2, 10

    torch.manual_seed(0)
    noise = torch.randn(n_samples, dim, 3)

    torch.manual_seed(0)
    out = euler_sampler(model, dim, n_samples, n_steps)
    assert torch.allclose(out, noise + 0.45, atol=1e-5)
