import torch
import torch.nn as nn
import torch.nn.functional as F

from src.interpolant import interpolant



def fm_loss(model: nn.Module, x1:torch.Tensor) -> torch.Tensor:
    """ 
    Flow Matching loss between predicted velocity and target velocity

    Args:
        model: Flow model
        x1: Target data torch.Tensor(B, chain_length, 3)

    Returns:
        loss: Flow matching loss torch.Tensor(dtype=torch.float32)
    """
    x0 = torch.randn_like(x1)
    t = torch.rand(size=(x1.shape[0], ), device=x1.device)
    xt, _ = interpolant(x0, x1, t)
    pred_vel = model(xt, t)
    true_vel = x1 - x0
    return F.mse_loss(true_vel, pred_vel)