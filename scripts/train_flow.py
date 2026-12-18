# %%
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import Adam

from frameflow.toy_data import generate_toy_chain, CA_CA_DIST
from frameflow.model import MLPFlowModel
from frameflow.train import train_loop
from frameflow.sampler import euler_sampler

device = "cuda" if torch.cuda.is_available() else "cpu"

# data
torch.manual_seed(10)
n_train, chain_length = 10000, 4
X = generate_toy_chain(n_train, chain_length)
train_set = TensorDataset(X)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True)


# model
hidden_dim = 128
model = MLPFlowModel(chain_length, hidden_dim).to(device)
optimizer = Adam(model.parameters(), lr=1e-3)
n_epochs = 500
verbose = True

# train
loss = train_loop(model, train_loader, optimizer, n_epochs, verbose)
# %%
# generate samples
n_samples = 1000
n_steps = 100
samples = euler_sampler(model, chain_length, n_samples, n_steps)


# check distances
pred = (samples[:, :-1, :] - samples[:, 1:, :]).norm(dim=-1)
print(f"Samples Mean: {pred.mean()}, Std: {pred.std()}")

assert abs(pred.mean() - CA_CA_DIST) < 0.1
assert pred.std() < 0.5

# %%
