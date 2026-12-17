import torch

def generate_toy_chain(B, N):
    steps = torch.randn(size=(B, N - 1, 3))
    steps = steps / steps.norm(dim=-1, keepdim=True) * 3.8
    steps = torch.cat((torch.zeros(size=(B, 1, 3)), steps), dim=1)

    pos = torch.cumsum(steps, dim=1)
    assert pos.shape == (B, N, 3)
    assert torch.allclose((pos[:, 1:, :] - pos[:, :-1, :]).norm(dim=-1),
                          torch.full(size=(B, N - 1), fill_value=3.8), 
                                     atol=1e-4)

    return pos


