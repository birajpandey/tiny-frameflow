import torch
import torch.nn as nn


class flow_model(nn.Module):
    def __init__(self, input_dim: torch.int, hidden_dim: torch.int) -> torch.Tensor:
        super().__init__()    
        self.flatten = nn.Flatten(start_dim=1, end_dim=-1)
        self.net = nn.Sequential(nn.Linear(input_dim + 1, hidden_dim),
                                 nn.ReLU(),
                                 nn.Linear(hidden_dim, hidden_dim),
                                 nn.ReLU(),
                                 nn.Linear(hidden_dim, hidden_dim),
                                 nn.ReLU(),
                                 nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xt: torch.Tensor(batch_size, chain_length, 3)
            t: torch.Tensor(batch_size, )

        Returns:
            vel: torch.Tensor(batch_size, chain_length, 3
        """
        xt_flat = self.flatten(xt)
        t = t.reshape(-1, 1)
        inp = torch.cat((xt_flat, t), dim=1)
        out = self.net(inp)

        assert out.shape == xt_flat.shape
        return out.view(xt.shape)