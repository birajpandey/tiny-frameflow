import torch


def exp_map(w: torch.Tensor) -> torch.Tensor:
    """
    Returns rotation matrix from a vector


    Args:
        w: torch.Tensor(B, 3)
    Returns:
        R: torch.Tensor(B, 3, 3)
    """
    assert w.shape[-1:] == (3,)
    B = w.shape[0]

    # axis and angle
    norm = w.norm(dim=1, keepdim=True)
    v = w / (norm + 1e-8)
    theta = norm.reshape(-1, 1, 1)

    # construct K
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    zeros = torch.zeros_like(vx)
    K = torch.stack([zeros, -vz, vy, vz, zeros, -vx, -vy, vx, zeros], dim=-1).view(
        B, 3, 3
    )

    Identity = torch.eye(3, device=w.device, dtype=torch.float32).expand(B, 3, 3)
    R = Identity + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)
    assert R.shape == (B, 3, 3)
    return R


def log_map(R: torch.Tensor) -> torch.Tensor:
    """
    Returns vector from a rotation matrix
    Args:
        R: torch.Tensor(B, 3, 3)

    Returns:
        w: torch.Tensor(B, 3)

    """
    assert R.shape[-2:] == (3, 3)

    trace = R.diagonal(dim1=-2, dim2=-1).sum(-1)
    theta = torch.arccos(torch.clamp((trace - 1) / 2, -1, 1)).reshape(-1, 1, 1)

    # Find K and extract components
    K = (R - R.transpose(-1, -2)) / (2 * torch.sin(theta) + 1e-8)
    vx = K[:, 2, 1]
    vy = K[:, 0, 2]
    vz = K[:, 1, 0]
    v = torch.stack([vx, vy, vz], dim=-1)

    # Rescale unit axis by the angle
    w = v * theta.squeeze(-2)
    assert w.shape == (R.shape[0], 3), f"Shape of w is {w.shape}"
    return w


def sample_R(n_points: int, seed: int = None) -> torch.Tensor:
    """
    Args:
        n_points: number of points

    Returns:
        R: torch.Tensor((n_points, 3, 3))
    """
    if seed is not None:
        torch.manual_seed(seed)

    quat = torch.randn((n_points, 4))
    quat /= quat.norm(dim=1, keepdim=True)

    x, y, z, w = quat.unbind(-1)

    R = torch.stack(
        [
            1 - 2 * (y**2 + z**2),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x**2 + z**2),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x**2 + y**2),
        ],
        dim=-1,
    ).reshape(n_points, 3, 3)

    assert R.shape == (n_points, 3, 3)
    return R
