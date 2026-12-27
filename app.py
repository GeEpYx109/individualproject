import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.ticker import MaxNLocator

st.set_page_config(layout="wide")
st.title("Потенциал заряженных тел")

SEED = 0
EPS = 1e-12


def ball(x, y, z, r0=1.0):
    return x**2 + y**2 + z**2 <= r0**2


def cylinder(x, y, z, r0=1.0, h=2.0):
    return (x**2 + y**2 <= r0**2) & (z >= 0) & (z <= h)


def make_rho(shape, rho0=1.0):
    def rho(x, y, z):
        value = rho0(x, y, z) if callable(rho0) else rho0
        return np.where(shape(x, y, z), value, 0.0)

    return rho


def potential_mc(points, rho, bounds, N=300_000):
    (x0, x1), (y0, y1), (z0, z1) = bounds

    rng = np.random.default_rng(SEED)

    x = rng.uniform(x0, x1, N)
    y = rng.uniform(y0, y1, N)
    z = rng.uniform(z0, z1, N)

    density = rho(x, y, z)
    charged = density != 0

    src = np.column_stack([x[charged], y[charged], z[charged]])
    w = density[charged]

    V_box = (x1 - x0) * (y1 - y0) * (z1 - z0)

    points = np.atleast_2d(points)
    result = np.empty(len(points))

    for k, p in enumerate(points):
        d = np.sqrt(((src - p) ** 2).sum(axis=1) + EPS)
        result[k] = V_box / N * (w / d).sum()

    return result


def potential_surface_mc(points, src, w, sigma):
    N = len(src)

    if callable(sigma):
        sigma = sigma(src[:, 0], src[:, 1], src[:, 2])

    sw = sigma * w

    points = np.atleast_2d(points)
    result = np.empty(len(points))

    for k, p in enumerate(points):
        d = np.sqrt(((src - p) ** 2).sum(axis=1) + EPS)
        result[k] = (sw / d).sum() / N

    return result


def mesh_from_param(param, u_range, v_range, nu, nv):
    u = np.linspace(u_range[0], u_range[1], nu + 1)
    v = np.linspace(v_range[0], v_range[1], nv + 1)

    U, V = np.meshgrid(u, v, indexing="ij")
    P = param(U.ravel(), V.ravel()).reshape(nu + 1, nv + 1, 3)

    p00 = P[:-1, :-1].reshape(-1, 3)
    p10 = P[1:, :-1].reshape(-1, 3)
    p01 = P[:-1, 1:].reshape(-1, 3)
    p11 = P[1:, 1:].reshape(-1, 3)

    return np.concatenate([
        np.stack([p00, p10, p11], axis=1),
        np.stack([p00, p11, p01], axis=1)
    ])


def sample_triangles(triangles, N):
    rng = np.random.default_rng(SEED)

    tri = np.asarray(triangles, dtype=float)
    A, B, C = tri[:, 0], tri[:, 1], tri[:, 2]

    areas = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    S = areas.sum()

    idx = rng.choice(len(tri), size=N, p=areas / S)

    s1 = np.sqrt(rng.random(N))
    r2 = rng.random(N)

    a = 1 - s1
    b = s1 * (1 - r2)
    c = s1 * r2

    src = a[:, None] * A[idx] + b[:, None] * B[idx] + c[:, None] * C[idx]
    w = np.full(N, S)

    return src, w


def sphere_surface(r0, N, n=60):
    def param(theta, phi):
        return np.column_stack([
            r0 * np.sin(theta) * np.cos(phi),
            r0 * np.sin(theta) * np.sin(phi),
            r0 * np.cos(theta)
        ])

    triangles = mesh_from_param(param, (0, np.pi), (0, 2 * np.pi), n, 2 * n)
    return sample_triangles(triangles, N)

def ball_total_charge(r0, rho0):
    return (4 / 3) * np.pi * rho0 * r0**3


@st.cache_data(show_spinner=False)
def calc_ball(r0, rho0, N):
    r_max = 5 * r0
    r_values = np.union1d(np.linspace(0, r_max, 100), [r0])

    points = np.column_stack([r_values, np.zeros_like(r_values), np.zeros_like(r_values)])

    rho = make_rho(lambda x, y, z: ball(x, y, z, r0), rho0)

    bounds = ((-r0, r0), (-r0, r0), (-r0, r0))

    u = potential_mc(points, rho, bounds, N=N)
    return r_values, u


def cylinder_total_charge(r0, h, rho0):
    return np.pi * r0**2 * h * rho0


def cylinder_bounds(r0, h):
    return ((-r0, r0), (-r0, r0), (0, h))


@st.cache_data(show_spinner=False)
def calc_cylinder(r0, h, rho0, N):
    L = max(r0, h)
    z_values = np.union1d(np.linspace(-2 * L, h + 2 * L, 100), [0.0, h])

    points = np.column_stack([np.zeros_like(z_values), np.zeros_like(z_values), z_values])

    rho = make_rho(lambda x, y, z: cylinder(x, y, z, r0, h), rho0)

    bounds = ((-r0, r0), (-r0, r0), (0, h))

    u = potential_mc(points, rho, bounds, N=N)
    return z_values, u


PLANES = {
    "xz": (0, 2, 1),
    "xy": (0, 1, 2),
    "yz": (1, 2, 0),
}


def plane_points(plane, offset, bounds, m, margin=2.0):
    ia, ib, ic = PLANES[plane]

    center = [(lo + hi) / 2 for lo, hi in bounds]
    half = max((hi - lo) / 2 for lo, hi in bounds)
    w = margin * half

    a = np.linspace(center[ia] - w, center[ia] + w, m)
    b = np.linspace(center[ib] - w, center[ib] + w, m)
    A, B = np.meshgrid(a, b)

    points = np.zeros((A.size, 3))
    points[:, ia] = A.ravel()
    points[:, ib] = B.ravel()
    points[:, ic] = offset

    return A, B, points


def potential_on_plane(compute, bounds, plane, offset, m):
    A, B, points = plane_points(plane, offset, bounds, m)
    U = compute(points).reshape(A.shape)
    return A, B, U


def shape_on_plane(shape, bounds, plane, offset, m=300):
    A, B, points = plane_points(plane, offset, bounds, m)
    inside = shape(points[:, 0], points[:, 1], points[:, 2]).reshape(A.shape)
    return A, B, inside


@st.cache_data(show_spinner=False)
def calc_cylinder_plane(r0, h, rho0, N, plane, offset, m):
    bounds = cylinder_bounds(r0, h)

    rho = make_rho(lambda x, y, z: cylinder(x, y, z, r0, h), rho0)

    A, B, U = potential_on_plane(lambda points: potential_mc(points, rho, bounds, N=N), bounds, plane, offset, m)

    Af, Bf, inside = shape_on_plane(lambda x, y, z: cylinder(x, y, z, r0, h), bounds, plane, offset)

    return A, B, U, Af, Bf, inside


def sphere_total_charge(r0, sigma0):
    return 4 * np.pi * r0**2 * sigma0


@st.cache_data(show_spinner=False)
def calc_sphere(r0, sigma0, N):
    r_max = 5 * r0
    r_values = np.union1d(np.linspace(0, r_max, 100), [r0])

    points = np.column_stack([r_values, np.zeros_like(r_values), np.zeros_like(r_values)])

    src, w = sphere_surface(r0, N)
    u = potential_surface_mc(points, src, w, sigma0)
    return r_values, u


def fine_grid(ax, nx=20, ny=16):
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nx))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=ny))
    ax.minorticks_on()
    ax.grid(which="major", alpha=0.6)
    ax.grid(which="minor", alpha=0.2, linestyle=":")


def plot_radial(r_values, u, r0, title, body_name):
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(r_values, u, color="tab:blue", label="Численный потенциал")
    ax.axvline(r0, color="gray", linestyle="--", label=f"Граница {body_name}")

    ax.set_xlabel("Расстояние от центра r")
    ax.set_ylabel("Потенциал φ(r)")
    ax.set_title(title)

    fine_grid(ax)

    ax.legend()
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    return fig


def plot_ball(r_values, u, r0):
    return plot_radial(r_values, u, r0, "Потенциал равномерно заряженного шара", "шара")


def plot_sphere(r_values, u, r0):
    return plot_radial(r_values, u, r0, "Потенциал равномерно заряженной сферы", "сферы")


def plot_cylinder(z_values, u, h):
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(z_values, u, color="tab:blue", label="Численный потенциал")
    ax.axvline(0, color="gray", linestyle="--", label="Основания цилиндра")
    ax.axvline(h, color="gray", linestyle="--")

    ax.set_xlabel("Координата z вдоль оси цилиндра")
    ax.set_ylabel("Потенциал φ(z)")
    ax.set_title("Потенциал равномерно заряженного цилиндра на его оси")

    fine_grid(ax)

    ax.legend()
    ax.set_ylim(bottom=0)

    return fig


def plot_heatmap(A, B, U, Af, Bf, inside, plane, title):
    labels = {"xz": ("x", "z"), "xy": ("x", "y"), "yz": ("y", "z")}
    xlabel, ylabel = labels[plane]

    vmin = U.min()
    vmax = U.max()

    fig, ax = plt.subplots(figsize=(7, 6))

    D = vmax - vmin
    q = 1.5
    c = 1 - np.clip((vmax - U) / D, 0, 1) ** (1 / q)

    cf = ax.pcolormesh(A, B, c, shading="gouraud", cmap="turbo", vmin=0, vmax=1)

    if inside.any():
        ax.contour(Af, Bf, inside.astype(float), levels=[0.5], colors="cyan", linewidths=2)

    cb = fig.colorbar(cf, ax=ax, label="Потенциал φ (шкала растянута у максимума)")

    fractions = np.array([0, 0.01, 0.05, 0.2, 0.5, 1.0])
    tick_values = vmax - D * fractions

    cb.set_ticks(1 - fractions ** (1 / q))
    cb.set_ticklabels([f"{v:.2f}" for v in tick_values])

    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    return fig


def n_sidebar(prefix):
    return st.sidebar.select_slider("Число случайных точек N", options=[300_000, 500_000, 1_000_000], value=300_000, key=f"{prefix}_N")


def ball_sidebar():
    st.sidebar.header("Параметры шара")

    r0 = st.sidebar.slider("Радиус шара r₀", 0.5, 3.0, 1.0, key="ball_r0")
    rho0 = st.sidebar.slider("Плотность заряда ρ₀", 0.5, 3.0, 1.0, key="ball_rho0")

    N = n_sidebar("ball")
    return r0, rho0, N


def show_ball():
    r0, rho0, N = ball_sidebar()

    with st.spinner("Вычисляем потенциал..."):
        r_values, u = calc_ball(r0, rho0, N)

    Q = ball_total_charge(r0, rho0)

    st.latex(r"\varphi(\vec r) = \int_V \frac{\rho(\vec r\,')}{|\vec r-\vec r\,'|}\,dV'")
    st.write(f"Полный заряд шара Q = {Q:.4f}")

    fig = plot_ball(r_values, u, r0)
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


def cylinder_sidebar():
    st.sidebar.header("Параметры цилиндра")

    r0 = st.sidebar.slider("Радиус основания r₀", 0.5, 3.0, 1.0, key="cyl_r0")
    h = st.sidebar.slider("Высота h", 0.5, 5.0, 2.0, key="cyl_h")
    rho0 = st.sidebar.slider("Плотность заряда ρ₀", 0.5, 3.0, 1.0, key="cyl_rho0")

    view = st.sidebar.radio("Что показать", ["График на оси", "Карта в плоскости"], key="cyl_view")

    return r0, h, rho0, view


def cylinder_axis_sidebar():
    return n_sidebar("cyl")


def cylinder_map_sidebar(r0, h):
    plane_names = {
        "xz (срез при постоянном y)": "xz",
        "xy (срез при постоянном z)": "xy",
        "yz (срез при постоянном x)": "yz",
    }

    plane = plane_names[st.sidebar.selectbox("Плоскость среза", list(plane_names), key="cyl_plane")]

    ic = PLANES[plane][2]
    lo, hi = cylinder_bounds(r0, h)[ic]
    span = hi - lo
    third = "xyz"[ic]

    offset = st.sidebar.slider(f"Положение плоскости ({third} = ...)", float(lo - 0.25 * span), float(hi + 0.25 * span), float((lo + hi) / 2), key=f"cyl_offset_{plane}")

    quality = st.sidebar.radio("Качество карты", ["Быстро", "Обычное", "Точное"], index=1, key="cyl_quality")

    m, N = {
        "Быстро": (50, 10_000),
        "Обычное": (60, 30_000),
        "Точное": (60, 100_000),
    }[quality]

    return plane, offset, m, N


def show_cylinder():
    r0, h, rho0, view = cylinder_sidebar()

    Q = cylinder_total_charge(r0, h, rho0)

    st.latex(r"\varphi(\vec r) = \int_V \frac{\rho(\vec r\,')}{|\vec r-\vec r\,'|}\,dV'")
    st.write(f"Полный заряд цилиндра Q = {Q:.4f}")

    if view == "График на оси":
        N = cylinder_axis_sidebar()

        with st.spinner("Вычисляем потенциал..."):
            z_values, u = calc_cylinder(r0, h, rho0, N)

        fig = plot_cylinder(z_values, u, h)
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

    else:
        plane, offset, m, N = cylinder_map_sidebar(r0, h)

        with st.spinner("Вычисляем карту потенциала..."):
            A, B, U, Af, Bf, inside = calc_cylinder_plane(r0, h, rho0, N, plane, offset, m)

        fig = plot_heatmap(A, B, U, Af, Bf, inside, plane, "Потенциал заряженного цилиндра в плоскости среза")

        st.pyplot(fig, use_container_width=False)
        plt.close(fig)


def sphere_sidebar():
    st.sidebar.header("Параметры сферы")

    r0 = st.sidebar.slider("Радиус сферы r₀", 0.5, 3.0, 1.0, key="sphere_r0")
    sigma0 = st.sidebar.slider("Поверхностная плотность σ₀", 0.1, 3.0, 1.0, key="sphere_sigma0")

    N = n_sidebar("sphere")
    return r0, sigma0, N


def show_sphere():
    r0, sigma0, N = sphere_sidebar()

    with st.spinner("Вычисляем потенциал..."):
        r_values, u = calc_sphere(r0, sigma0, N)

    Q = sphere_total_charge(r0, sigma0)

    st.latex(r"\varphi(\vec r) = \int_S \frac{\sigma(\vec r\,')}{|\vec r-\vec r\,'|}\,dS'")
    st.write(f"Полный заряд сферы Q = {Q:.4f}")

    fig = plot_sphere(r_values, u, r0)
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


shape = st.sidebar.selectbox("Тело", ["Заряженный шар", "Заряженный цилиндр", "Заряженная сфера"])
if shape == "Заряженный шар":
    show_ball()
elif shape == "Заряженный цилиндр":
    show_cylinder()
elif shape == "Заряженная сфера":
    show_sphere()