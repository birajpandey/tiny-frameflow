import numpy as np
import torch
import pytest
from torch.utils.data import TensorDataset, DataLoader

from frameflow.model import MLPFlowModel
from frameflow.toy_data import generate_toy_chain
from frameflow.train import train_loop


@pytest.fixture()
def inputs():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, chain_length = 1000, 4
    X = generate_toy_chain(B, chain_length)
    train_set = TensorDataset(X)
    torch.manual_seed(0)
    train_loader = DataLoader(train_set, batch_size=10, shuffle=True)

    model = MLPFlowModel(chain_length, 128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    return model, train_loader, optimizer


def test_train_loss_shape(inputs):
    model, train_loader, optimizer = inputs

    n_epochs = 2
    loss = train_loop(model, train_loader, optimizer, n_epochs, verbose=False)
    assert isinstance(loss, list)
    assert len(loss) == n_epochs


def test_train_loss_decreases(inputs):
    model, train_loader, optimizer = inputs
    n_epochs = 10
    loss = train_loop(model, train_loader, optimizer, n_epochs, verbose=False)
    loss = np.array(loss)
    assert loss[-1] < loss[0]
