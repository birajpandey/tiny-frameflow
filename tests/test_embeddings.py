import torch
from frameflow.embeddings import timestep_embedding, NodeEmbedder


def test_sinusoidal_embedding_shape():
    torch.manual_seed(0)
    t = torch.rand((3,))
    e = timestep_embedding(t, 4)
    assert e.shape == (3, 4)


def test_sinusoidal_embedding_zero():
    t = torch.zeros((1,))
    dim = 4
    predicted = timestep_embedding(t, dim)
    true = torch.tensor([0, 1, 0, 1], dtype=torch.float32).reshape(1, -1)
    torch.testing.assert_close(predicted, true)


def test_sinusoidal_embedding_ones():
    t = torch.ones((1,))
    dim = 4
    predicted = timestep_embedding(t, dim)
    true = torch.tensor(
        [0.841471, 0.540302, 0.010000, 0.999950], dtype=torch.float32
    ).reshape(1, -1)
    torch.testing.assert_close(predicted, true, atol=1e-4, rtol=1e-4)


def test_sinusoidal_embedding_diff_t_same_dim():
    t1 = torch.ones((1,))
    t2 = torch.ones((1,)) * 0.1
    dim = 6
    e1 = timestep_embedding(t1, dim)
    e2 = timestep_embedding(t2, dim)
    assert not torch.allclose(e1, e2, atol=1e-4, rtol=1e-4)


def test_NodeEmbedder_shape():
    torch.manual_seed(0)
    batch_size, n_res = 4, 20
    max_chain_length, d_model = 20, 6
    res_idx = torch.arange(n_res).expand(batch_size, -1)
    t = torch.rand(batch_size)

    embedder = NodeEmbedder(d_model, max_chain_length)
    e = embedder(res_idx, t)
    assert e.shape == (batch_size, n_res, d_model)


def test_NodeEmbedder_unequal_diff_residue():
    torch.manual_seed(0)
    batch_size = 1
    max_chain_length, d_model = 20, 6
    res_idx_1 = torch.tensor([0, 1, 2, 3, 4, 5, 6], dtype=torch.long).reshape(1, -1)
    res_idx_2 = torch.tensor([0, 1, 2, 3, 0, 0, 6], dtype=torch.long).reshape(1, -1)
    t = torch.rand(batch_size)

    embedder = NodeEmbedder(d_model, max_chain_length)
    e1 = embedder(res_idx_1, t)
    e2 = embedder(res_idx_2, t)
    torch.testing.assert_close(e1[:, :4], e2[:, :4], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(e1[:, -1], e2[:, -1], atol=1e-4, rtol=1e-4)
    assert not torch.allclose(e1[:, 4], e2[:, 4], atol=1e-4, rtol=1e-4)
    assert not torch.allclose(e1[:, 5], e2[:, 5], atol=1e-4, rtol=1e-4)


def test_NodeEmbedder_t_dependence():
    torch.manual_seed(0)
    batch_size = 1
    max_chain_length, d_model = 20, 6
    res_idx = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long).reshape(1, -1)
    t1 = torch.ones((batch_size,)) * 0.9
    t2 = torch.ones((batch_size,)) * 0.1

    embedder = NodeEmbedder(d_model, max_chain_length)
    e1 = embedder(res_idx, t1)
    e2 = embedder(res_idx, t2)
    assert not torch.allclose(e1, e2, atol=1e-4, rtol=1e-4)

    diff = e1 - e2
    torch.testing.assert_close(
        diff[:, :1, :].expand_as(diff[:, 1:, :]), diff[:, 1:, :], atol=1e-4, rtol=1e-4
    )
