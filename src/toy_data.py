import torch

CA_CA_DIST = 3.8 #angstroms


def generate_toy_chain(batch_size:int, chain_length:int) -> torch.Tensor:
    """
    Generates a #D coordinates of a toy protein chain sequence with 3.8 angstrom 
    spacing. The first point sits at the origin.

    Returns:
        pos: torch.Tensor of size (batch_size, chain_length, 3)
    """
    
    steps = torch.randn(size=(batch_size, chain_length - 1, 3))
    steps = steps / steps.norm(dim=-1, keepdim=True) * CA_CA_DIST
    steps = torch.cat((torch.zeros(size=(batch_size, 1, 3)), steps), dim=1)

    pos = torch.cumsum(steps, dim=1)
    assert pos.shape == (batch_size, chain_length, 3)

    return pos


