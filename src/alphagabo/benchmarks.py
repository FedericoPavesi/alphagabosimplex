"""
Benchmark functions on the probability simplex (paper, Sec. 5.1).

Following Jaquier et al. (2020), a Euclidean test function g is defined on the tangent space at a base point b and
moved to the simplex through the logarithmic map. Here the logarithmic map is the one of the unit sphere, applied
after the sphere map x -> sqrt(x):

    F(x) = g( c * L_b(x) ),   L_b(x) = Log_{sqrt(b)}(sqrt(x)) without its first coordinate,

where c is a rescaling factor. The minimum F = 0 is attained at x = b.
"""

import numpy as np

__all__ = ["SimplexBenchmark", "Ackley", "Rosenbrock", "Griewank", "BENCHMARKS", "make_benchmark"]


def _sphere_log(p, q):
    """Logarithmic map of the unit sphere at p applied to the rows of q (batch-safe)."""
    inner = np.clip(np.sum(p * q, axis=-1, keepdims=True), -1.0, 1.0)
    theta = np.arccos(inner)
    v = q - inner * p
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    eps = np.finfo(float).eps
    return (theta + eps) / (v_norm + eps) * v


class SimplexBenchmark:
    """Base class: subclasses implement `euclidean(u)` for tangent coordinates u of shape (N, d)."""

    default_rescaling = 1.0

    def __init__(self, n: int, base=None, x_rescaling=None):
        """
        :param n: number of components (the domain is Delta^{n-1} in R^n)
        :param base: base point = location of the optimum (default: barycenter of the simplex)
        :param x_rescaling: rescaling c of the tangent coordinates (default: value used in the paper)
        """
        self.n = n
        self.base = np.full(n, 1.0 / n) if base is None else np.asarray(base, dtype=float)
        self.x_rescaling = self.default_rescaling if x_rescaling is None else x_rescaling

    def tangent_coordinates(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return _sphere_log(np.sqrt(self.base)[None], np.sqrt(x))[:, 1:]

    def __call__(self, x):
        """Function values at the rows of x (points of the simplex), shape (N,)."""
        return self.euclidean(self.tangent_coordinates(x))

    def euclidean(self, u):
        raise NotImplementedError

    @property
    def optimum(self):
        """(x*, F(x*))."""
        return self.base, float(self(self.base)[0])


class Ackley(SimplexBenchmark):
    default_rescaling = 2.0

    def euclidean(self, u):
        u = self.x_rescaling * u
        d = u.shape[1]
        a, b, c = 20.0, 0.2, 2 * np.pi
        return (-a * np.exp(-b * np.sqrt(np.sum(u ** 2, axis=1) / d))
                - np.exp(np.sum(np.cos(c * u), axis=1) / d) + a + np.exp(1.0))


class Rosenbrock(SimplexBenchmark):
    default_rescaling = 1.0

    def euclidean(self, u):
        u = self.x_rescaling * (u + 1.0)  # optimum moved to the base point
        return np.sum(100 * (u[:, 1:] - u[:, :-1] ** 2) ** 2 + (1 - u[:, :-1]) ** 2, axis=1)


class Griewank(SimplexBenchmark):
    default_rescaling = 2.0

    def euclidean(self, u):
        u = self.x_rescaling * u
        i = np.arange(1, u.shape[1] + 1)
        return np.sum(u ** 2, axis=1) / 4000.0 - np.prod(np.cos(u / np.sqrt(i)), axis=1) + 1.0


BENCHMARKS = {"Ackley": Ackley, "Rosenbrock": Rosenbrock, "Griewank": Griewank}


def make_benchmark(name: str, n: int, base=None, x_rescaling=None) -> SimplexBenchmark:
    if name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark {name!r}; available: {sorted(BENCHMARKS)}")
    return BENCHMARKS[name](n, base=base, x_rescaling=x_rescaling)
