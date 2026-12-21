import pytest
import torch
from torch.linalg import det
from scipy.spatial.transform import Rotation as Rot

from frameflow.rotations import exp_map, log_map, sample_R


@pytest.fixture()
def w():
    torch.manual_seed(0)
    w = torch.randn((4, 3))
    return w / w.norm(dim=1, keepdim=True) * torch.rand(4, 1) * 3.0


@pytest.fixture()
def w_zero():
    return torch.zeros((4, 3))


@pytest.fixture()
def identity():
    return torch.eye(3).expand(4, 3, 3)


@pytest.fixture()
def R():
    torch.manual_seed(0)
    quat = torch.randn((4, 4))
    quat /= quat.norm(dim=1, keepdim=True)
    R = Rot.from_quat(quat).as_matrix()
    return torch.from_numpy(R).float()


def test_exp_map_zero(w_zero, identity):
    torch.testing.assert_close(exp_map(w_zero), identity, atol=1e-4, rtol=1e-4)


def test_exp_gives_valid_rotation_matrix(w, identity):
    R = exp_map(w)
    torch.testing.assert_close(R @ R.transpose(-1, -2), identity, atol=1e-4, rtol=1e-4)
    ones = torch.ones(4)
    torch.testing.assert_close(det(R), ones)


def test_log_map_zero(w_zero, identity):
    torch.testing.assert_close(log_map(identity), w_zero, atol=1e-4, rtol=1e-4)


def test_exp_log(w, R):
    torch.testing.assert_close(log_map(exp_map(w)), w, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(exp_map(log_map(R)), R, atol=1e-4, rtol=1e-4)


def test_sample_R(R):
    predicted = sample_R(4, seed=0)
    torch.testing.assert_close(predicted, R, atol=1e-4, rtol=1e-4)


def test_sample_R_valid_rotations(identity):
    rot = sample_R(4, seed=10)
    torch.testing.assert_close(
        rot @ rot.transpose(-1, -2), identity, atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(det(rot), torch.ones(4), atol=1e-4, rtol=1e-4)
