import torch
from frameflow.rotations import log_map, exp_map


def interpolant(
    x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given 3D coordinates of x0 and x1 along with time t, returns the position and velocity.

    Args:
        x0: torch.Tensor(batch_size, chain_length, 3)
        x1: torch.Tensor(batch_size, chain_length, 3)
        t: torch.Tensor(batch_size, )

    Returns:
        position: torch.Tensor(batch_size, chain_length, 3)
        velocity: torch.Tensor(batch_size, chain_length, 3)
    """
    assert x0.shape == x1.shape
    assert t.shape == (x0.shape[0],)

    t = t.view(-1, 1, 1)
    position = (1 - t) * x0 + t * x1
    velocity = x1 - x0

    assert position.shape == x0.shape
    assert velocity.shape == x0.shape
    return (position, velocity)


def rotation_interpolant(
    R0: torch.Tensor, R1: torch.Tensor, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the geodesic interpolant for rotation matrices.
    Rt = R0 @ exp(t * log(R0.T @ R1))
    vt = log(R0.T @ R1)


    Args:
        R0: torch.Tensor(B, 3, 3)
        R1: torch.Tensor(B, 3, 3)
        t: torch.Tensor(B,)

    Returns:
        Rt: torch.Tensor(B, 3, 3)
        vt: torch.Tensor(B, 3)
    """
    assert R0.shape[-2:] == (3, 3)
    assert R1.shape[-2:] == (3, 3)
    assert t.shape == (R0.shape[0],)
    vt = log_map(R0.transpose(-1, -2) @ R1)
    t = t.reshape(-1, 1)
    Rt = R0 @ exp_map(t * vt)

    assert Rt.shape == R0.shape
    assert vt.shape == (R0.shape[0], 3)

    return Rt, vt
