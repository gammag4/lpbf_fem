import sys
import torch
import torchquad as tq
from loguru import logger
import einx
import torch
import cupy as cp
from cupyx.scipy.sparse.linalg import cg
import torch.utils.dlpack as dlpack


tq.set_up_backend("torch", data_type="float32")

# suppress torchquad print stuff
logger.remove()
logger.add(sys.stderr, level="WARNING") 


def print_b_spline():
    xc0 = (torch.stack(torch.meshgrid(*[torch.arange(j) for j in (20, 20, 20)], indexing='ij'), dim=-1) - 0) *0.3 - 1
    tensor = compute_b_spline(xc0, c)
    
    # Assuming 'tensor' is your (n, 4) array
    # Columns: 0=x, 1=y, 2=z, 3=f(x,y,z)
    x = xc0[..., 0].detach().cpu().numpy().flatten()
    y = xc0[..., 1].detach().cpu().numpy().flatten()
    z = xc0[..., 2].detach().cpu().numpy().flatten()
    f = tensor.detach().cpu().numpy().flatten()
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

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


def b_spline_3d_offset(n, l, do, i, x):
    return b_spline_3d(n, l, i, [x[..., j] + o for j, o in zip(range(3), do)])


def grad_b_spline_3d_offset(n, l, do, i, x):
    return grad_b_spline_3d(n, l, i, [x[..., j] + o for j, o in zip(range(3), do)])


# surface: tensor (...n (triangles), 3 (points), 3 (coords)), func(p: tensor (...n (points), 3 (coords))): tensor: (...n,)
def integrate_over_surface(surface, func, N=1000):
    a, b, c = surface[..., 0, :], surface[..., 1, :], surface[..., 2, :]
    u, v = b - a, c - a
    J_const = torch.linalg.norm(torch.linalg.cross(u, v), dim=-1)

    def surface_integrand(st):
        s, t = st[..., 0], st[..., 1]
        p = a + (s * (1 - t))[..., None, None] * u + (s * t)[..., None, None] * v
        J = s[..., None] * J_const
        res = func(p) * J
        return res.sum(dim=-1)
    
    simpson = tq.Simpson()
    res = simpson.integrate(
        surface_integrand,
        dim=2,
        N=N,
        integration_domain=[[0, 1], [0, 1]],
        backend="torch"
    )
    return res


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


def setup_fem_solver(n_splines, spline_degree, starting_data_points, data_points_interval, u_ext):
    # num splines: k
    # degree: n
    # data points interval: dl
    # data points: k2
    # knots: k + n + 1
    # data points distribution: k2 + 2 (start offset is floor(n+1) end offset is ceil(n+1) and they stay in the middle)
    # spline interval: l = dl * (k2 + 1) / (k + n)
    # data points offset: o = dl
    device = starting_data_points.device
    nsx, nsy, nsz = n_splines
    ndx, ndy, ndz = starting_data_points.shape
    dlx, dly, dlz = data_points_interval
    slx, sly, slz = [dl * (k2 + 1) / (k + spline_degree) for dl, k, k2 in zip((dlx, dly, dlz), (nsx, nsy, nsz), (ndx, ndy, ndz))]
    nd = (ndx, ndy, ndz)
    sl = (slx, sly, slz) # spline l
    dl = (dlx, dly, dlz) # data l
    do = dl # data offset

    # x: tensor shape (...n, 3), c: tensor shape (ndx, ndy, ndz)
    def compute_b_spline_helper(x, c, f):
        res = torch.zeros(x.shape[:-1])
        x = x + torch.tensor(do)
        #x = [x[..., j] + o for j, o in zip(range(3), do)] #TODO remove

        for i in range(0, nsx):
            for j in range(0, nsy):
                for k in range(0, nsz):
                    bsp = f(spline_degree, sl, (i, j, k), x)
                    res += bsp * c[i, j, k]
        
        return res

    compute_b_spline = lambda x, c: compute_b_spline_helper(x, c, b_spline_3d)
    compute_grad_b_spline = lambda x, c: compute_b_spline_helper(x, c, grad_b_spline_3d)

    def compute_heat(c):
        # heat = torch.zeros(starting_data_points.shape)
        # for a in range(0, ndx):
        #     for b in range(0, ndy):
        #         for c in range(0, ndz):
        #             compute_b_spline(xc0, c)
        #             Q = lambda x: (-0.5 * (x - laser_pos).pow(2).sum(dim=-1)).exp() / torch.tensor(2 * torch.pi).pow(3 / 2)
        #             f_b = lambda x: b_spline_3d_offset(spline_degree, sl, do, (a, b, c), x) * Q(x)
        #             heat[a, b, c] = integrate_over_boundary_box(f_b, device, N_int, integration_domain)
        return compute_b_spline(xc0, c)

    xc0 = torch.stack(torch.meshgrid(*[torch.arange(j, device=device) for j in starting_data_points.shape], indexing='ij'), dim=-1)
    c0 = torch.zeros((nsx, nsy, nsz), device=device)
    (c0, *err) = solve_nonlinear2(compute_heat, starting_data_points, c0, iterations=100)
    heat0 = compute_heat(c0).clamp(min=0)
    print('start temp mean min max: ', heat0.mean(), heat0.min(), heat0.max()) #TODO

    M2 = torch.zeros((ndx, ndy, ndz, nsx, nsy, nsz), device=device)
    B2 = torch.zeros((ndx, ndy, ndz, nsx, nsy, nsz), device=device)
    b2 = torch.zeros((ndx, ndy, ndz), device=device)

    # heat diffusion properties
    rho = 0.5 * 8000
    c_p = 500
    kappa = 0.5
    h = 15

    N_int = 1000
    integration_domain = [[l, l * (n - 1)] for l, n in zip(dl, nd)] # TODO is this right?

    print('creating matrices')

    for a in range(0, ndx):
        for b in range(0, ndy):
            for c in range(0, ndz):
                print(a, b, c)
                for i in range(0, nsx):
                    for j in range(0, nsy):
                        for k in range(0, nsz):
                            f_MB = lambda x: b_spline_3d_offset(spline_degree, sl, do, (i, j, k), x) * b_spline_3d_offset(spline_degree, sl, do, (a, b, c), x)
                            f_K = lambda x: (grad_b_spline_3d_offset(spline_degree, sl, do, (i, j, k), x) * grad_b_spline_3d_offset(spline_degree, sl, do, (a, b, c), x)).sum(dim=-1)
                            Mabcijk = integrate_over_volume(f_MB, N_int, integration_domain)
                            Kabcijk = integrate_over_volume(f_K, N_int, integration_domain)
                            Babcijk = integrate_over_boundary_box(f_MB, device, N_int, integration_domain)

                            M2[a, b, c, i, j, k] = rho * c_p * Mabcijk
                            B2[a, b, c, i, j, k] = kappa * Kabcijk + h * Babcijk
    
    for a in range(0, ndx):
        for b in range(0, ndy):
            for c in range(0, ndz):
                f_b = lambda x: b_spline_3d_offset(spline_degree, sl, do, (a, b, c), x)
                b2[a, b, c] = h * u_ext * integrate_over_boundary_box(f_b, device, N_int, integration_domain)

    print('matrices created')

    def compute_next(f, c_last, delta_t):
        M2_view = M2.view(ndx * ndy * ndz, nsx * nsy * nsz)
        B2_view = B2.view(ndx * ndy * ndz, nsx * nsy * nsz)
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
    P_l = 200
    r_l = 0.00004
    v_l = 0.8
    alpha_l = 40000
    idk = 0.0001 # TODO
    
    # TODO we assume v = 0 for now (time-independent)
    Q = lambda x, y, z: idk * 2 * alpha_l * A_l * P_l / (torch.pi * r_l ** 2) * ((-2 / (r_l ** 2)) * (x + z).square() - alpha_l * y).exp()
    
    # TODO add delta_t
    def compute_f(laser_pos, laser_on):
        f = torch.zeros((ndx, ndy, ndz), device=device)
        if not laser_on:
            return f

        o = torch.tensor([laser_pos[0] + do[0], integration_domain[1][1], laser_pos[2] + do[2]])
        for a in range(0, ndx):
            for b in range(0, ndy):
                for c in range(0, ndz):
                    f_b = lambda x: b_spline_3d_offset(spline_degree, sl, do, (a, b, c), x) * Q(x[..., 0] - o[0], o[1] - x[..., 1], x[..., 2] - o[2])
                    f[a, b, c] = integrate_over_boundary_box(f_b, device, N_int, integration_domain)
        
        return f

    def update_fem(laser_pos, laser_on, c_last, delta_t):
        laser_pos = torch.tensor(laser_pos)

        f = compute_f(laser_pos, laser_on)
        c = compute_next(f, c_last, delta_t)
        heat = compute_heat(c)
        print('temp mean min max: ', heat.mean(), heat.min(), heat.max()) #TODO
        return heat, c

    return c0, update_fem


# exported:
# c_start, update_fem(laser_pos, laser_on, c_last, delta_t) -> heat, c
