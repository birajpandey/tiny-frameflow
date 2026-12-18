import torch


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
