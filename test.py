import torch
import einx
from fem import *


def tests():
    eps = 1e-4

    sums2 = b_spline_all(3, 1, 9, torch.arange(14)).sum(dim=0)
    sums = b_spline_3d_all(3, 1, 9, (torch.arange(14)).unsqueeze(-1).repeat(1, 3)).sum(dim=(0, 1, 2))

    assert 'partition of unity failed', torch.allclose(sums2, torch.ones_like(sums2), atol=1e-5)
    assert 'partition of unity 3d failed', torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    assert 'bound integral failed', abs(integrate_over_boundary_box(lambda x: torch.stack([x.prod(dim=-1), x.prod(dim=-1)]), 'cuda:0', 1000, integration_domain=[[1, 2], [1, 2], [1, 2]]).sum().item() - 81/2) < eps
    assert 'vol integral failed', abs(integrate_over_volume(lambda x: torch.stack([x.prod(dim=-1), x.prod(dim=-1)]), 1000, integration_domain=[[1, 2], [1, 2], [1, 2]]).sum().item() - 27/4) < eps

    print('tests passed')
