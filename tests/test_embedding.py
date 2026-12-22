import torch
from frameflow.embeddings import timestep_embedding, NodeEmbedder



def test_sinusoidal_embedding_shape():
    torch.manual_seed(0)    
    t = torch.rand((3, ))
    e = timestep_embedding(t, 4)
    assert e.shape == (3, 4)

def test_sinusoidal_embedding_zero():
    t = torch.zeros((1, ))
    dim = 4
    predicted = timestep_embedding(t, dim)    
    true = torch.tensor([0, 1, 0, 1], dtype=torch.float32).reshape(1, -1)
    torch.testing.assert_close(predicted, true)


def test_NodeEmbedder_shape():
    torch.manual_seed(0)
    batch_size, n_res = 4, 5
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

