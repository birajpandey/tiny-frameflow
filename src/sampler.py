import torch
import torch.nn as nn


@torch.no_grad()
def euler_sampler(model: nn.Module, chain_length: int, n_samples: int, n_steps: int) -> torch.Tensor:
    """
    Forward Euler sampler xt = xt-1 + dt * vt

    Args:
        model:
        chain_length: Length of residue
        n_samples: number of samples 
        n_steps: number of euler steps

    Returns:
        x1: Samples from the model torch.tensor(n_samples, chain_length, 3)
    """
    model.eval()
    device = next(model.parameters()).device
    xt = torch.randn(size=(n_samples, chain_length, 3), device=device)
    for i in range(n_steps):
        dt = 1 / n_steps
        t = torch.full(size=(n_samples,), fill_value=i * dt, device=device)
        vt = model(xt, t)
        t = t.view(-1, *[1] * (xt.ndim - 1))
        xt += dt * vt
    return xt.detach().cpu()