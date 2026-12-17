import torch
from src.toy_data import generate_toy_chain, ATOM_DIST


def test_ca_distance():
    B = 5
    N= 20
    X = generate_toy_chain(batch_size=B, chain_length=N)

    assert torch.allclose((X[:, 1:, :] - X[:, :-1, :]).norm(dim=1),
                          torch.full(size=(B, N), fill_value=ATOM_DIST),
                          atol=1e-4), "CA distances aren't 3.8 angstroms"



