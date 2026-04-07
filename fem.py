import torch
import torchquad as tq
import einx


def b_spline(n, l, i, x):
    if n == 0:
        return ((x >= l * i) & (x < l * (i + 1))).float()

    return b_spline(n - 1, l, i, x) * (x - l * i) / (l * n) + b_spline(n - 1, l, i + 1, x) * (l * (i + n + 1) - x) / (l * n)


def b_spline3d(n, l, i, x):
    i, j, k = i
    x, y, z = x[..., 0], x[..., 1], x[..., 2]
    return b_spline(n, l, i, x) * b_spline(n, l, j, y) * b_spline(n, l, k, z)


def grad_b_spline3d(n, l, i, x):
    i, j, k = i
    x, y, z = x[..., 0], x[..., 1], x[..., 2]

    sx, sy, sz = [b_spline(n, l, i2, x2) for i2, x2 in zip((i, j, k), (x, y, z))]
    dx, dy, dz = [n * (b_spline(n - 1, l, i2, x2) / (l * n) - b_spline(n - 1, l, i2 + 1, x2) / (l * n)) for i2, x2 in zip((i, j, k), (x, y, z))]
    
    x1 = dx * sy * sz
    y1 = sx * dy * sz
    z1 = sx * sy * dz

    return torch.stack([x1, y1, z1], dim=-1)


# surface: tensor (...n (triangles), 3 (points), 3 (coords)), func(p: tensor (...n (points), 3 (coords))): tensor: (...n,)
def integrate_over_surface(surface, func, N=1000):
    a, b, c = surface[..., 0, :], surface[..., 1, :], surface[..., 2, :]
    u, v = b - a, c - a
    J_const = torch.linalg.norm(torch.linalg.cross(u, v), dim=-1)

    def surface_integrand(st):
        s, t = st[..., 0], st[..., 1]
        p = a + s * (1 - t) * u + s * t * v
        J = u * J_const
        
        return func(p) * J
    
    simpson = tq.Simpson()
    res = simpson.integrate(
        surface_integrand,
        dim=2,
        N=N,
        integration_domain=[[0, 1], [0, 1]],
        backend="torch"
    )
    return res


# TODO
# func(p: tensor (...n (points), 3 (coords))): tensor: (...n,)
def integrate_over_volume(func, N=1000, integration_domain=[[0, 1], [0, 1], [0, 1]]):
    def volume_integrand(xyz):
        return func(xyz)
    
    simpson = tq.Simpson()
    res = simpson.integrate(
        volume_integrand,
        dim=3,
        N=N,
        integration_domain=integration_domain,
        backend="torch"
    )
    return res


def create_plane(n1, n2, device, plane=1, x_plane=0):
    x1, x2 = [torch.arange(i, device=device) for i in (n1, n2)]
    x1, x2 = torch.meshgrid(x1, x2, indexing='ij')
    grid = torch.stack([x1, x2], dim=-1)
    triangle1 = torch.concat([(grid + i).unsqueeze(-2) for i in (0, torch.tensor([0, 1], device=device), torch.tensor([1, 0], device=device))], dim=-2)
    triangle2 = torch.concat([(grid + i).unsqueeze(-2) for i in (torch.tensor([0, 1], device=device), torch.tensor([1, 0], device=device), torch.tensor([1, 1], device=device))], dim=-2)

    grid = einx.rearrange('... (b p1) t x, ... (b p2) t x -> (... b (p1 + p2)) t x', triangle1, triangle2, p1=1, p2=1)
    x1, x2, x3 = grid[..., 0], grid[..., 1], torch.full(grid[..., 0].shape, x_plane, device=device)

    g = [x1, x2]
    g.insert(plane, x3)
    grid = torch.stack(g, dim=-1)

    return grid


def create_rect_cuboid_surface(nx, ny, nz, device):
    x1, x2 = create_plane(ny, nz, device, plane=0, x_plane=0), create_plane(ny, nz, device, plane=0, x_plane=nx)
    y1, y2 = create_plane(nx, nz, device, plane=0, x_plane=0), create_plane(nx, nz, device, plane=0, x_plane=ny)
    z1, z2 = create_plane(nx, ny, device, plane=0, x_plane=0), create_plane(nx, ny, device, plane=0, x_plane=nz)

    return torch.concat([x1, x2, y1, y2, z1, z2], dim=-3)


tq.set_up_backend("torch", data_type="float32")
device = torch.device("cuda")


x, y, z = 4, 4, 4
n_dim = 3
n_nodes = (x + 1) * (y + 1) * (z + 1)
n_el = x * y * z
nodes_per_el = 8

node_list = torch.zeros(n_nodes)
element_list = torch.zeros((n_el, nodes_per_element))
bcs = torch.ones(node_list.shape)
bcs[0, 0] = -1 # dirichlet bc



surface = torch.zeros((n, 3, 3), device=device)
#normals = torch.zeros((n, 3)) # not needed for this
