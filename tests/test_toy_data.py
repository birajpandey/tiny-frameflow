import torch
from src.toy_data import generate_toy_chain, CA_CA_DIST


def test_ca_distance():
    batch_size = 5
    chain_length = 20
    X = generate_toy_chain(batch_size, chain_length)

    assert torch.allclose((X[:, 1:, :] - X[:, :-1, :]).norm(dim=-1),
                          torch.full(size=(batch_size, chain_length - 1), fill_value=CA_CA_DIST),
                          atol=1e-4), "CA distances aren't 3.8 angstroms"



