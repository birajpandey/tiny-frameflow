import torch

ATOM_DIST = 3.8 #angstroms


def generate_toy_chain(batch_size, chain_length):
    B = batch_size
    N = chain_length
    steps = torch.randn(size=(B, N - 1, 3))
    steps = steps / steps.norm(dim=-1, keepdim=True) * ATOM_DIST
    steps = torch.cat((torch.zeros(size=(B, 1, 3)), steps), dim=1)

    pos = torch.cumsum(steps, dim=1)
    assert pos.shape == (B, N, 3)

    return pos


