import pytest
import torch
import torch.nn as nn
from src.model import MLPFlowModel
from src.sampler import euler_sampler

@pytest.fixture()
def inputs():
    chain_length = 10
    model = MLPFlowModel(chain_length, 128)
    return model, chain_length



def test_sampler_shape(inputs):
    model, chain_length = inputs
    n_steps = 10
    N = 100

    samples = euler_sampler(model, chain_length, N, n_steps)
    assert samples.shape == (N, chain_length, 3)


