import torch
import torch.nn as nn


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Returns sinusoidal embedding for t.
    embed(t, 2i) = sin(t / 10000 ^ (2 * i / dim))
    embed(t, 2i + 1) = cos(t / 10000 ^ (2 * i / dim))

    Args:
        t: torch.Tensor(batch_size, )
        dim: int

    Returns:
        e: torch.tensor(batch_size, dim)

    """
    assert dim % 2 == 0
    assert isinstance(dim, int)
    batch_size = len(t)
    t = t.reshape(-1, 1)

    i = torch.arange(int(dim / 2), dtype=torch.float32, device=t.device).expand(
        t.shape[0], -1
    )
    freqs = 1 / 1e4 ** (2 * i / dim)
    angles = t * freqs

    e = torch.empty((t.shape[0], dim), dtype=torch.float32, device=t.device)
    e[:, 0::2] = torch.sin(angles)
    e[:, 1::2] = torch.cos(angles)
    assert e.shape == (batch_size, dim)
    return e


class NodeEmbedder(nn.Module):
    """
    Returns the embedding for a residue i at time t. Uses learnable embedding for position and sinusoidal embedding for time.
    """

    def __init__(self, d_model: int, max_chain_length: int):
        super().__init__()
        assert d_model % 2 == 0
        self.d_model = d_model
        self.max_chain_length = max_chain_length
        self.embedding = nn.Embedding(max_chain_length, self.d_model)

    def forward(self, res_idx: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            res_idx: torch.LongTensor(batch_size, n_res)
            t: torch.Tensor(batch_size, )

        Returns:
            embedding: torch.Tensor (batch_size, n_res, d_model)

        """
        assert res_idx.max() <= self.max_chain_length
        assert res_idx.min() >= 0
        assert res_idx.shape[0] == t.shape[0]
        assert res_idx.dtype == torch.long

        batch_size, n_res = res_idx.shape

        t_embedding = timestep_embedding(t, self.d_model).reshape(
            batch_size, 1, self.d_model
        )
        pos_embedding = self.embedding(res_idx)
        e = t_embedding + pos_embedding
        assert e.shape == (batch_size, n_res, self.d_model)
        return e
