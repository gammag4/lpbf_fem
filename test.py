import pytest
import torch
import torch.testing as tt
import einx
from fem import *


def assert_tensor(res, gt, atol, msg):
    assert torch.allclose(res, gt, atol=2e-4), f'{msg}:\nval: {res}\ngt: {gt}'


def assert_val(res, gt, atol, msg):
    assert abs(res - gt) < atol, f'{msg}:\nval: {res}\ngt: {gt}'


def tests():
    eps = 1e-4

    res = b_spline_all(3, 1, 5, torch.arange(9)).sum(dim=0)
    gt = torch.tensor([0.0000, 0.1667, 0.8333, 1.0000, 1.0000, 1.0000, 0.8333, 0.1667, 0.0000])
    assert_tensor(res, gt, eps, 'partition of unity failed')

    res = b_spline_3d_all(3, (1.0, 1.0, 1.0), (5, 5, 5), (torch.arange(9)).unsqueeze(-1).repeat(1, 3)).sum(dim=(0, 1, 2))
    gt = torch.tensor([0.0000, 0.0046, 0.5787, 1.0000, 1.0000, 1.0000, 0.5787, 0.0046, 0.0000])
    assert_tensor(res, gt, eps, 'partition of unity 3d failed')

    res = integrate_over_boundary_box(lambda x: torch.stack([x.prod(dim=-1), x.prod(dim=-1)]), 'cuda:0', 1000, integration_domain=[[1, 2], [1, 2], [1, 2]]).sum().item()
    gt = 81/2
    assert_val(res, gt, eps, 'bound integral failed')

    res = integrate_over_volume(lambda x: torch.stack([x.prod(dim=-1), x.prod(dim=-1)]), 1000, integration_domain=[[1, 2], [1, 2], [1, 2]]).sum().item()
    gt = 27/4
    assert_val(res, gt, eps, 'vol integral failed')

    print('tests passed')


tests()
