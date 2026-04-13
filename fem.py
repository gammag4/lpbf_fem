import sys
from loguru import logger
import einx
import torch
import torchquad as tq
import cupy as cp
from cupyx.scipy.sparse.linalg import cg
import torch.utils.dlpack as dlpack
import matplotlib.pyplot as plt
import matplotlib.cm as cm


tq.set_up_backend("torch", data_type="float32")

# suppress torchquad print stuff
logger.remove()
logger.add(sys.stderr, level="WARNING") 


def plot_heatmap(x, y):
    # 1. Prepare data (ensure it's on CPU and converted to numpy)
    x_np = x.detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()

    # 2. Set up the 3D plot
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # 3. Create the scatter plot
    # x[:, 0] is X, x[:, 1] is Y, and y is the height (Z)
    img = ax.scatter(x_np[:, 0], x_np[:, 1], y_np, 
                    c=y_np, cmap='magma', alpha=0.8)

    # 4. Add labels and colorbar
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_zlabel('Function Value (y)')
    fig.colorbar(img, ax=ax, label='Value Intensity')

    plt.show()


def plot_func(tensor, x):
    # x = (torch.stack(torch.meshgrid(*[torch.arange(j) for j in (20, 20, 20)], indexing='ij'), dim=-1) - 0) * 0.3 - 1
    
    # Assuming 'tensor' is your (n, 4) array
    # Columns: 0 = x, 1 = y, 2 = z, 3 = f(x, y, z)
    if type(x) is torch.Tensor:
        y = x[..., 1].detach().cpu().numpy().flatten()
        z = x[..., 2].detach().cpu().numpy().flatten()
        x = x[..., 0].detach().cpu().numpy().flatten()
    else:
        y = x[..., 1].flatten()
        z = x[..., 2].flatten()
        x = x[..., 0].flatten()
    f = tensor.detach().cpu().numpy().flatten()

    # 1. Normalize your f values to [0, 1] for the colormap
    f_min, f_max = f.min(), f.max()
    f_norm = (f - f_min) / (f_max - f_min)

    # 2. Get RGB colors from a colormap (e.g., 'viridis')
    colors = cm.viridis(f_norm)

    # 3. Set the Alpha channel (index 3) based on f
    # Here, alpha = f_norm (values closer to 0 are more transparent)
    colors[..., 3] = f_norm

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Pass the RGBA array to 'c'
    # Note: Do not use 'cmap' here as 'c' already contains color info
    scatter = ax.scatter(x, y, z, c=colors)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.show()


def solve_linear_cp(A, b, x0, maxiter=100):
    A_cp = cp.from_dlpack(dlpack.to_dlpack(A))
    b_cp = cp.from_dlpack(dlpack.to_dlpack(b))
    x0_cp = cp.from_dlpack(dlpack.to_dlpack(x0))

    # A x = b
    x_cp, info = cg(A_cp, b_cp, x0=x0_cp, maxiter=maxiter)

    x = dlpack.from_dlpack(x_cp.toDlpack())
    return x


def solve_nonlinear2(f, b, x0, iterations=100):
    x = x0.clone().detach().requires_grad_(True)
    optimizer = torch.optim.LBFGS([x])

    def closure():
        optimizer.zero_grad()
        loss = torch.sum((f(x) - b)**2) # Objective: f(x) - b = 0
        loss.backward(retain_graph=True)
        return loss

    # 4. Run optimization steps
    for _ in range(iterations):
        optimizer.step(closure)

    with torch.no_grad():
        error = f(x) - b
        return x, error.square().max(), error.square().mean(), error.square().sum()


# solves f(x) = b starting at x0
def solve_nonlinear(f, b, x0, iterations=100):
    x = x0.clone().detach().requires_grad_(True)
    for _ in range(iterations):
        y = f(x)
        error = y - b
        
        # Calculate Jacobian/Derivative dy/dx
        # For scalar x, this is just error.backward()
        # For vector x, use torch.autograd.functional.jacobian
        grad = torch.autograd.grad(y.sum(), x)[0]
        
        # Newton step: x = x - f(x)/f'(x)
        with torch.no_grad():
            x -= error / grad
    return x, error.square().max(), error.square().mean(), error.square().sum()


# x is tensor shape (...n) with n x vals
def b_spline(n, l, i, x):
    if n == 0:
        return ((x >= l * i) & (x < l * (i + 1))).float()

    return b_spline(n - 1, l, i, x) * (x - l * i) / (l * n) + b_spline(n - 1, l, i + 1, x) * (l * (i + n + 1) - x) / (l * n)


# x is tensor shape (...n, 3) with n points
def b_spline_3d(n, l, i, x):
    i, j, k = i
    lx, ly, lz = l
    if type(x) is torch.Tensor:
        x, y, z = x[..., 0], x[..., 1], x[..., 2]
    else:
        x, y, z = x

    return b_spline(n, lx, i, x) * b_spline(n, ly, j, y) * b_spline(n, lz, k, z)


# x is tensor shape (...n, 3) with n points
def grad_b_spline_3d(n, l, i, x):
    i, j, k = i
    lx, ly, lz = l
    if type(x) is torch.Tensor:
        x, y, z = x[..., 0], x[..., 1], x[..., 2]
    else:
        x, y, z = x

    sx, sy, sz = [b_spline(n, l2, i2, x2) for i2, l2, x2 in zip((i, j, k), (lx, ly, lz), (x, y, z))]
    dx, dy, dz = [(1 / l2) * (b_spline(n - 1, l2, i2, x2) - b_spline(n - 1, l2, i2 + 1, x2)) for i2, l2, x2 in zip((i, j, k), (lx, ly, lz), (x, y, z))]
    
    x1 = dx * sy * sz
    y1 = sx * dy * sz
    z1 = sx * sy * dz

    return torch.stack([x1, y1, z1], dim=-1)


def b_spline_all(n, l, nb, x):
    ndim = len(x.shape)
    k = nb + n # number of splines degree 0 to evaluate to compute nb splines degree n
    x = x.unsqueeze(0)
    i = torch.arange(k, device=x.device).reshape(-1, *([1] * ndim))
    b = ((i * l <= x) & (x < (i + 1) * l)).float()
    for k in range(1, n + 1):
        i = i[:-1]
        b = (1 / (k * l)) * ((x - i * l) * b[:-1] + ((i + k + 1) * l - x) * b[1:])

    return b


# n is spline degree
# l = (lx, ly, lz) is interval between splines
# nb = (nbx, nby, nbz) is number of splines
# x is tensor shape (...n, 3) with n points
# returns shape (*nb, *x.shape)
def b_spline_3d_all(n, l, nb, x):
    orig_shape = x.shape[:-1]
    if type(x) is torch.Tensor:
        x = (x[..., 0], x[..., 1], x[..., 2])

    bx, by, bz = [b_spline_all(n, l2, n2, x2).reshape(n2, -1) for n2, l2, x2 in zip(nb, l, x)]
    
    return einx.dot('a n, b n, c n -> a b c n', bx, by, bz).reshape((*nb, *orig_shape))


# n is spline degree
# l = (lx, ly, lz) is interval between splines
# nb = (nbx, nby, nbz) is number of splines
# x is tensor shape (...n, 3) with n points
# returns shape (*nb, *x.shape, 3)
def grad_b_spline_3d_all(n, l, nb, x):
    orig_shape = x.shape[:-1]
    if type(x) is torch.Tensor:
        x = (x[..., 0], x[..., 1], x[..., 2])
    
    bx, by, bz = [b_spline_all(n, l2, n2, x2).reshape(n2, -1) for n2, l2, x2 in zip(nb, l, x)]
    dx, dy, dz = [(1 / l2) * (b_spline_all(n - 1, l2, n2, x2) - b_spline_all(n - 1, l2, n2 + 1, x2)[1:]).reshape(n2, -1) for n2, l2, x2 in zip(nb, l, x)]
    
    x1 = einx.dot('a n, b n, c n -> a b c n', dx, by, bz).reshape((*nb, *orig_shape))
    y1 = einx.dot('a n, b n, c n -> a b c n', bx, dy, bz).reshape((*nb, *orig_shape))
    z1 = einx.dot('a n, b n, c n -> a b c n', bx, by, dz).reshape((*nb, *orig_shape))
    
    return torch.stack([x1, y1, z1], dim=-1)


# surface: tensor (...n (triangles), 3 (points), 3 (coords)), func(p: tensor (...n (points), 3 (coords))): tensor: (...n,)
def integrate_over_surface(surface, func, N=1000):
    a, b, c = surface[..., 0, :], surface[..., 1, :], surface[..., 2, :]
    u, v = b - a, c - a
    J_const = torch.linalg.norm(torch.linalg.cross(u, v), dim=-1)

    def surface_integrand(st):
        s, t = st[..., 0], st[..., 1]
        p = a + (s * (1 - t))[..., None, None] * u + (s * t)[..., None, None] * v
        J = s[..., None] * J_const
        p_shape = p.shape[:-1]
        f = func(p.reshape(-1, 3))
        res = f.reshape(*f.shape[:-1], *p_shape) * J
        return res.sum(dim=-1).movedim(-1, 0)
    
    integrator = tq.Simpson()
    res = integrator.integrate(
        surface_integrand,
        dim=2,
        N=N,
        integration_domain=[[0, 1], [0, 1]],
        backend="torch"
    )
    return res.float()


# func(p: tensor (...n (points), 3 (coords))): tensor: (...n,)
def integrate_over_volume(func, N=1000, integration_domain=[[0, 1], [0, 1], [0, 1]]):
    def volume_integrand(xyz):
        return func(xyz).movedim(-1, 0)

    integrator = tq.Simpson()
    res = integrator.integrate(
        volume_integrand,
        dim=3,
        N=N,
        integration_domain=integration_domain,
        backend="torch"
    )
    return res.float()


# func(p: tensor (...n (points), 3 (coords))): tensor: (...n,)
def integrate_over_boundary_box(func, device, N=1000, integration_domain=[[0, 1], [0, 1], [0, 1]]):
    (sx, ex), (sy, ey), (sz, ez) = integration_domain
    surface = torch.tensor([
        [[sx, sy, sz], [sx, sy, ez], [sx, ey, sz]],
        [[sx, ey, sz], [sx, sy, ez], [sx, ey, ez]],

        [[ex, sy, sz], [ex, ey, sz], [ex, sy, ez]],
        [[ex, ey, sz], [ex, ey, ez], [ex, sy, ez]],

        [[sx, sy, sz], [sx, ey, sz], [ex, sy, sz]],
        [[ex, sy, sz], [sx, ey, sz], [ex, ey, sz]],

        [[sx, sy, ez], [ex, sy, ez], [sx, ey, ez]],
        [[ex, sy, ez], [ex, ey, ez], [sx, ey, ez]],

        [[sx, sy, sz], [ex, sy, sz], [sx, sy, ez]],
        [[sx, sy, ez], [ex, sy, sz], [ex, sy, ez]],

        [[sx, ey, sz], [sx, ey, ez], [ex, ey, sz]],
        [[sx, ey, ez], [ex, ey, ez], [ex, ey, sz]],
    ], dtype=torch.float32, device=device)

    return integrate_over_surface(surface, func, N)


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


def setup_fem_solver(spline_degree, starting_data_points, data_points_interval, u_ext):
    # num splines: k
    # degree: n
    # data points interval: lp
    # data points: k2
    # knots: k + n + 1
    # data points distribution: k2 + 2 (start offset is floor(n+1) end offset is ceil(n+1) and they stay in the middle)
    # spline interval: l = lp * (k2 + 1) / (k + n)
    # data points offset: o = lp
    device = starting_data_points.device
    sdeg = spline_degree
    np = starting_data_points.shape # number of points
    lp = (data_points_interval,) * 3 # interval between points
    od = torch.tensor([((sdeg + 1) / 2) * l for l in (lp)], device=device)

    # x: tensor shape (...n, 3), c: tensor shape np
    compute_b_spline_all = lambda x: b_spline_3d_all(sdeg, lp, np, x + od)
    compute_grad_b_spline_all = lambda x: grad_b_spline_3d_all(sdeg, lp, np, x + od)

    x0 = torch.stack(torch.meshgrid(*[torch.arange(j, device=device) * l for j, l in zip(np, lp)], indexing='ij'), dim=-1)
    bsp0 = compute_b_spline_all(x0)
    compute_heat = lambda c: einx.dot('a b c, a b c i j k -> i j k', c, bsp0)

    print('computing initial indices...')

    c0 = torch.zeros(np, device=device)
    (c0, *err) = solve_nonlinear2(compute_heat, starting_data_points, c0, iterations=30)
    heat0 = compute_heat(c0)

    print('initial indices computed')
    print('start temp mean min max: ', heat0.mean().item(), heat0.min().item(), heat0.max().item())

    M2 = torch.zeros((*np, *np), device=device)
    B2 = torch.zeros((*np, *np), device=device)
    b2 = torch.zeros(np, device=device)

    # heat diffusion properties
    rho = 4000.0
    c_p = 500.0
    kappa = 0.5
    h = 15.0

    N_int = 1500
    integration_domain = [[0, l * (nb - 1)] for l, nb in zip(lp, np)]

    print('creating matrices...')

    f_MB = lambda x: (lambda res: einx.dot('a b c n, i j k n -> a b c i j k n', res, res))(compute_b_spline_all(x))
    f_K = lambda x: (lambda res: einx.dot('a b c n n2, i j k n n2 -> a b c i j k n n2', res, res).sum(dim=-1))(compute_grad_b_spline_all(x))

    M2 = rho * c_p * integrate_over_volume(f_MB, N_int, integration_domain)
    B2 = kappa * integrate_over_volume(f_K, N_int, integration_domain) + h * integrate_over_boundary_box(f_MB, device, N_int, integration_domain)

    f_b = lambda x: compute_b_spline_all(x)
    b2 = h * u_ext * integrate_over_boundary_box(f_b, device, N_int, integration_domain)

    print('matrices created')

    def compute_next(f, c_last, delta_t):
        M2_view = M2.view(np.numel(), np.numel())
        B2_view = B2.view(np.numel(), np.numel())
        b2_view = b2.view(-1)
        c_last_view = c_last.view(-1)
        f_view = f.view(-1)

        A = M2_view + delta_t * B2_view
        b = M2_view @ c_last_view + delta_t * (b2_view + f_view)

        # A x = b
        # c = torch.linalg.lstsq(A, b).solution
        c = solve_linear_cp(A, b, c_last_view, maxiter=1000)
        # (c, *err) = solve_nonlinear(lambda c: A @ c, b, c_last_view, iterations=100)
        # c = cg(A, b, x0=c_last_view, max_iter=100)
        c = c.reshape(c_last.shape)

        return c
    
    # laser properties
    A_l = 0.35
    P_l = 200.0
    r_l = 0.00004
    v_l = 0.8
    alpha_l = 50000.0

    # TODO we assume v = 0 for now (time-independent)
    # TODO using scaling factor of 10 for now bc with these properties the laser heats too slowly
    Q = lambda x, y, z: 10 * (2 * alpha_l * A_l * P_l / (torch.pi * r_l ** 2)) * ((-2 / (r_l ** 2)) * (x.square() + z.square()) - alpha_l * y).exp()

    # TODO add delta_t
    def compute_f(laser_pos, laser_on):
        if not laser_on:
            return torch.zeros(np, device=device)
        
        o = [laser_pos[2], integration_domain[1][1], laser_pos[0]] # TODO for some reason laser x z are reversed fix that
        int_range = [[o[0] - 3 * r_l, o[0] + 3 * r_l], [o[1] - 5 / alpha_l, o[1]], [o[2] - 3 * r_l, o[2] + 3 * r_l]]
        f_b = lambda x: compute_b_spline_all(x) * Q(x[..., 0] - o[0], o[1] - x[..., 1], x[..., 2] - o[2])
        f = integrate_over_volume(f_b, N_int, int_range)
        
        return f

    def update_fem(laser_pos, laser_on, c_last, delta_t):
        f = compute_f(laser_pos, laser_on)
        c = compute_next(f, c_last, delta_t)
        heat = compute_heat(c)
        return heat, c

    return c0, update_fem


# exported:
# c_start, update_fem(laser_pos, laser_on, c_last, delta_t) -> heat, c
