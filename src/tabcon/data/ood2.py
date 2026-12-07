"""Five held-out function families for the fixed-query OOD2 benchmark."""

import numpy as np
import pywt
from scipy.interpolate import BSpline

from tabcon.data.pfn_episode_generator import PFNEpisodeGenerator

FAMILIES = ("rational", "cubic_bspline", "db4_wavelet", "implicit", "lorenz_flow")
POOL = 1024
QUERIES = 16


def random_projection(x, rng):
    w = rng.normal(size=x.shape[1])
    v = x @ (w / np.linalg.norm(w))
    return (v - v[:POOL].mean()) / max(v[:POOL].std(), 1e-8)


def lorenz_rhs(state):
    x, y, z = state.T
    return np.column_stack((10 * (y - x), x * (28 - z) - y, x * y - 2.667 * z))


def integrate(state, steps):
    h = 0.35 / steps
    for _ in range(steps):
        k1 = lorenz_rhs(state)
        k2 = lorenz_rhs(state + h * k1 / 2)
        k3 = lorenz_rhs(state + h * k2 / 2)
        k4 = lorenz_rhs(state + h * k3)
        state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return state


def standardized_function(name, x, rng):
    u, v, w = [random_projection(x, rng) for _ in range(3)]
    if name == "rational":
        a, b, c, e = rng.normal(size=4)
        numerator = a + b * u + c * v + e * u * v
        denominator = 1 + (rng.uniform(0.6, 1.4) * w + rng.uniform(-0.5, 0.5)) ** 2
        raw = numerator / denominator
    elif name == "cubic_bspline":
        splines = []
        for axis in (u, v):
            inner = np.sort(rng.uniform(-1.8, 1.8, size=5))
            knots = np.r_[[-3.5] * 4, inner, [3.5] * 4]
            spline = BSpline(knots, rng.normal(size=len(knots) - 4), 3)
            splines.append(spline(axis))
        a, b = splines
        raw = a + 0.5 * b + rng.uniform(-0.6, 0.6) * a * b
    elif name == "db4_wavelet":
        _, psi, grid = pywt.Wavelet("db4").wavefun(level=12)
        raw = np.zeros(len(x))
        for scale in (1, 2, 4):
            for axis in (u, v):
                center = rng.uniform(-1.25, 1.25)
                raw += (
                    rng.normal()
                    * np.interp(
                        scale * (axis - center) + 3.5, grid, psi, left=0.0, right=0.0
                    )
                    / np.sqrt(scale)
                )
    elif name == "implicit":
        # g(z)=z+a*tanh(z-b)-c is strictly increasing; the root is in [c-a,c+a].
        a = rng.uniform(0.7, 2.0) + 0.5 * np.tanh(u) ** 2
        b = rng.uniform(0.5, 1.5) * v
        c = w + rng.uniform(-0.8, 0.8) * u * v
        low, high = c - a, c + a
        for _ in range(48):
            mid = (low + high) / 2
            negative = mid + a * np.tanh(mid - b) < c
            low, high = np.where(negative, mid, low), np.where(negative, high, mid)
        raw = (low + high) / 2
    elif name == "lorenz_flow":
        initial = np.column_stack(
            (8 * np.tanh(u), 10 * np.tanh(v), 24 + 8 * np.tanh(w))
        )
        coordinate = int(rng.integers(3))
        raw = integrate(initial, 256)[:, coordinate]
    else:
        raise ValueError(name)
    assert np.isfinite(raw).all() and raw[:POOL].std() > 1e-6
    return (raw - raw[:POOL].mean()) / raw[:POOL].std()


def mechanism_families():
    return (
        np.random.default_rng(2026110601)
        .permutation(np.repeat(FAMILIES, [7, 7, 6, 6, 6]))
        .tolist()
    )


class OOD2Generator(PFNEpisodeGenerator):
    @staticmethod
    def function_values(rng, X, family, *, n_context):
        dim = X.shape[1]
        size = int(rng.integers(1, min(9, dim + 1)))
        active = rng.choice(dim, size=size, replace=False)
        values = standardized_function(family, X[:, active].astype(float), rng)
        amplitude = float(np.exp(rng.uniform(-0.5, 0.8)))
        offset = float(rng.normal(scale=2))
        return (amplitude * values + offset).astype(np.float32)


def mechanism_episode(index, family):
    generator = OOD2Generator(
        base_seed=20261106,
        n_context_choices=(POOL,),
        n_query=QUERIES,
        families=(family,),
        query_shift_probability=0.0,
    )
    return generator.sample(index)
