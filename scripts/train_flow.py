#%%
import numpy as np
import matplotlib.pyplot as plt
import torch 
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import Adam

from frameflow.toy_data import generate_toy_chain
from frameflow.model import MLPFlowModel
from frameflow.train import train_loop
from frameflow.sampler import euler_sampler

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# data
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


fig = plt.figure()
plt.plot(np.arange(n_epochs), loss)
plt.title('Loss')

#%%
# generate samples 
n_samples = 1000
n_steps = 100
samples = euler_sampler(model, 
                        chain_length,
                        n_samples,
                        n_steps)


# check distsance
pred = (samples[:, :-1, :] - samples[:, 1:, :]).norm(dim=-1)
assert pred.shape == (n_samples, chain_length - 1), f"{pred.shape} != ({n_samples}, {chain_length - 1})"
print(f"Samples Mean: {pred.mean()}, Std: {pred.std()}")

# 
true = (X[:, :-1, :] - X[:, 1:, :]).norm(dim=-1)
print(f"Train Mean: {true.mean()}, Std: {true.std()}")
# %%
