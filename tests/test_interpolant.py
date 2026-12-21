import pytest
import torch
from frameflow.interpolant import interpolant, rotation_interpolant
from frameflow.rotations import log_map, sample_R
from torch.linalg import det


@pytest.fixture
def chains():
    torch.manual_seed(3)
    x0 = torch.randn(size=(4, 10, 3))
    x1 = torch.randn(size=(4, 10, 3))
    return x0, x1


def test_interpolant_shapes(chains):
    x0, x1 = chains
    t = torch.rand(size=(4,))

    pos, vel = interpolant(x0, x1, t)
    assert pos.shape == x1.shape
    assert vel.shape == x1.shape


def test_interpolant_endpoints(chains):
    x0, x1 = chains
    t0 = torch.zeros(size=(4,))
    t1 = torch.ones(size=(4,))

    pos_0, vel_0 = interpolant(x0, x1, t0)
    pos_1, vel_1 = interpolant(x0, x1, t1)

    assert torch.allclose(pos_0, x0, atol=1e-4)
    assert torch.allclose(pos_1, x1, atol=1e-4)
    assert torch.allclose(vel_0, x1 - x0, atol=1e-4)
    assert torch.allclose(vel_1, x1 - x0, atol=1e-4)


def test_interpolant_midpoint(chains):
    x0, x1 = chains
    t = torch.full(size=(4,), fill_value=0.5)

    pos, vel = interpolant(x0, x1, t)

    assert torch.allclose(pos, (x1 + x0) * 0.5, atol=1e-4)
    assert torch.allclose(vel, x1 - x0, atol=1e-4)


def test_interpolant_mixed_t(chains):
    x0, x1 = chains
    t = torch.tensor([0.0, 1.0, 0.0, 1.0])

    pos, _ = interpolant(x0, x1, t)
    assert torch.allclose(pos[0], x0[0])
    assert torch.allclose(pos[1], x1[1])


@pytest.fixture()
def rotations():
    R0 = sample_R(4, seed=0)
    R1 = sample_R(4, seed=1)
    return R0, R1


def test_rotation_interpolant_shapes(rotations):
    R0, R1 = rotations
    t = torch.rand((4,))
    Rt, vt = rotation_interpolant(R0, R1, t)
    assert Rt.shape == (4, 3, 3)
    assert vt.shape == (4, 3)


def test_rotation_interpolant_endpoints(rotations):
    R0, R1 = rotations
    zeros = torch.zeros(4)
    ones = torch.ones(4)
    R0_pred, v0_pred = rotation_interpolant(R0, R1, zeros)
    R1_pred, v1_pred = rotation_interpolant(R0, R1, ones)
    v_true = log_map(R0.transpose(-1, -2) @ R1)

    torch.testing.assert_close(R0_pred, R0)
    torch.testing.assert_close(R1_pred, R1)
    torch.testing.assert_close(v0_pred, v_true)
    torch.testing.assert_close(v1_pred, v_true)


def test_rotation_interpolant_midpoint(rotations):
    R0, R1 = rotations
    t = torch.ones(4) / 2
    Rt, vt = rotation_interpolant(R0, R1, t)
    identity = torch.eye(3).expand(4, 3, 3)
    torch.testing.assert_close(Rt @ Rt.transpose(-1, -2), identity)
    torch.testing.assert_close(
        det(Rt),
        torch.ones(
            4,
        ),
    )

    # test valid geodesic
    torch.testing.assert_close(
        vt / 2, log_map(R0.transpose(-2, -1) @ Rt), atol=1e-4, rtol=1e-4
    )
