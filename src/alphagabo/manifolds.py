"""
Manifolds used by alpha-GaBO (numpy, pymanopt 2.2 interface).

Notation (paper, Sec. 3-4): Delta^d is the probability simplex in R^{d+1}, S^d_{>=0} the closed positive orthant of
the unit sphere. The sphere map phi(x) = 2 sqrt(x) is an isometry between the Fisher-Rao simplex and the radius-2
orthant; here we use its rescaled version sqrt(x), which maps onto the unit sphere and multiplies the metric by 1/4.

- `PositiveOrthantSphere`  : S^d_{>=0}, geometry of alpha_0-GaBO (Levi-Civita connection, alpha = 0).
- `SimplexAlphaGeometry`   : Delta^d with the Fisher metric and the alpha-connection; closed-form exponential and
                             logarithmic maps for alpha = -1 (exponential connection, alpha_{-1}-GaBO) and alpha = +1
                             (mixture connection).
- `EuclideanSimplex`       : Delta^d as a subset of R^{d+1}, used by the Euclidean baselines (BORIS).
- `UnitInterval`           : Euclidean factor in [low, high] (e.g. the age of the concrete mixture).
"""

import numpy as np
from pymanopt.manifolds import Euclidean
from pymanopt.manifolds.manifold import Manifold, RiemannianSubmanifold


# ----------------------------------------------------------------------------------------------------------------------
# Sphere map
# ----------------------------------------------------------------------------------------------------------------------
def sphere_map(x):
    """Simplex -> unit-sphere positive orthant: x -> sqrt(x) (component-wise)."""
    return np.sqrt(np.asarray(x))


def inverse_sphere_map(s):
    """Unit-sphere positive orthant -> simplex: s -> s**2 (component-wise)."""
    return np.asarray(s) ** 2


def project_to_simplex(point, tol=1e-10):
    """
    Euclidean projection onto the probability simplex (Duchi et al., 2008) of every row of `point` (shape (N, n) or
    (N, 1, n)). Rows already on the simplex (up to `tol`) are returned unchanged.
    """
    X = np.asarray(point)
    d = X.shape[-1]
    sums = X.sum(axis=-1)
    on_manifold = (np.abs(sums - 1.0) <= tol) & np.all(X <= 1, axis=-1) & np.all(X >= -tol, axis=-1)

    Y = X.copy()
    idx = ~on_manifold
    if not np.any(idx):
        return Y

    V = X[idx]
    U = np.sort(V, axis=1)[:, ::-1]
    cssv = np.cumsum(U, axis=1)
    k = np.arange(1, d + 1)
    rho = (U - (cssv - 1) / k > 0).sum(axis=-1) - 1
    theta = (cssv[np.arange(len(rho)), rho] - 1.0) / (rho + 1.0)
    Y[idx] = np.maximum(V - theta[:, None], 0.0)
    return Y


def _random_orthant_point(n, radius=1.0, n_samples=None):
    """Uniform random point on the simplex mapped to the radius-r positive orthant: r * sqrt(E / sum(E)), E ~ Exp(1)."""
    if n_samples is None:
        e = np.random.exponential(scale=1.0, size=(n,))
        return radius * np.sqrt(e / np.sum(e))
    e = np.random.exponential(scale=1.0, size=(n_samples, n))
    return radius * np.sqrt(e / np.sum(e, axis=1, keepdims=True))


# ----------------------------------------------------------------------------------------------------------------------
# alpha = 0: positive orthant of the sphere
# ----------------------------------------------------------------------------------------------------------------------
class PositiveOrthantSphere(RiemannianSubmanifold):
    """
    Positive orthant {s in R^n : ||s|| = r, s_i >= 0} of the radius-r sphere, with the metric induced by R^n.
    Operations are batch-safe (leading batch dimension allowed). The orthant constraint itself is enforced by the
    acquisition optimizer (constrained trust regions).
    """

    def __init__(self, n: int, radius: float = 1.0):
        if n < 2:
            raise ValueError("n must be at least 2.")
        self.n = n
        self.radius = radius
        super().__init__(f"Positive orthant of the {n - 1}-sphere of radius {radius}", n - 1)

    @property
    def typical_dist(self):
        return np.pi * self.radius

    def inner_product(self, point, tangent_vector_a, tangent_vector_b):
        a = np.reshape(tangent_vector_a, (-1, self.n))
        b = np.reshape(tangent_vector_b, (-1, self.n))
        ip = np.sum(a * b, axis=-1) * self.radius ** 2
        return ip if ip.shape[0] > 1 else ip.squeeze()

    def norm(self, point, tangent_vector):
        return np.sqrt(self.inner_product(point, tangent_vector, tangent_vector))

    def dist(self, point_a, point_b):
        a = np.reshape(point_a, (-1, self.n))
        b = np.reshape(point_b, (-1, self.n))
        inner = np.clip(np.sum(a * b, axis=-1) / (self.radius ** 2), -1.0, 1.0)
        d = self.radius * np.arccos(inner)
        return d if d.shape[0] > 1 else d.squeeze()

    def projection(self, point, vector):
        p = np.reshape(point, (-1, self.n))
        v = np.reshape(vector, (-1, self.n))
        inner = np.sum(p * v, axis=-1, keepdims=True) / (self.radius ** 2)
        return (v - inner * p).reshape(vector.shape)

    to_tangent_space = projection

    def weingarten(self, point, tangent_vector, normal_vector):
        if len(point.shape) > 1:
            return -self.inner_product(point, point, normal_vector).reshape(-1, 1) * tangent_vector
        return -self.inner_product(point, point, normal_vector) * tangent_vector

    def exp(self, point, tangent_vector):
        p = np.reshape(point, (-1, self.n))
        v = np.reshape(tangent_vector, (-1, self.n))
        v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
        v_norm_safe = np.where(v_norm == 0, 1, v_norm)
        exp = p * np.cos(v_norm / self.radius) + (self.radius * np.sin(v_norm / self.radius) / v_norm_safe) * v
        return exp.reshape(point.shape)

    def retraction(self, point, tangent_vector):
        """First-order retraction: radial normalization of point + tangent_vector, clipped to the orthant."""
        return self._normalize(point + tangent_vector)

    def log(self, point_a, point_b):
        p = np.reshape(point_a, (-1, self.n))
        q = np.reshape(point_b, (-1, self.n))
        inner = np.clip(np.sum(p * q, axis=-1, keepdims=True) / (self.radius ** 2), -1.0, 1.0)
        theta = np.arccos(inner)
        v = q - inner * p
        v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
        eps = np.finfo(float).eps
        return (self.radius * theta + eps) / (v_norm + eps) * v

    def random_point(self, n_samples=None):
        """Image under the sphere map of a uniform random point of the simplex."""
        return _random_orthant_point(self.n, self.radius, n_samples)

    def random_tangent_vector(self, point):
        v = np.random.normal(size=point.shape)
        return self._normalize(self.projection(point, v))

    def transport(self, point_a, point_b, tangent_vector_a):
        return self.projection(point_b, tangent_vector_a)

    def pair_mean(self, point_a, point_b):
        return self._normalize(point_a + point_b)

    def zero_vector(self, point):
        return np.zeros_like(point)

    def project_point_back(self, point, tol=1e-10):
        """Map rows of `point` (shape (N, n) or (N, 1, n)) that left the orthant back onto it."""
        X = np.asarray(point)
        r = self.radius
        norms = np.linalg.norm(X, axis=-1)
        on_manifold = (np.abs(norms - r) <= tol) & np.all(X <= 1, axis=-1) & np.all(X >= -tol, axis=-1)

        Y = X.copy()
        idx = ~on_manifold
        if not np.any(idx):
            return Y

        Xp = X[idx]
        Xp_pos = np.maximum(Xp, 0.0)
        pos_norms = np.linalg.norm(Xp_pos, axis=-1)
        good = pos_norms > tol
        Yp = np.zeros_like(Xp)
        if np.any(good):
            Yp[good] = r * Xp_pos[good] / pos_norms[good][:, None]
        if np.any(~good):
            bad_idx = np.where(~good)[0]
            j = np.argmax(Xp[bad_idx], axis=-1)
            Yp[bad_idx, j] = r
        Y[idx] = Yp
        return Y

    def _normalize(self, array):
        """Clip to the non-negative orthant and rescale to radius r."""
        array = np.clip(array, 0, None)
        flat = np.reshape(array, (-1, self.n))
        norms = np.linalg.norm(flat, axis=-1, keepdims=True)
        norms_safe = np.where(norms == 0, 1, norms)
        return (self.radius * flat / norms_safe).reshape(array.shape)


# ----------------------------------------------------------------------------------------------------------------------
# alpha-geometry of the simplex
# ----------------------------------------------------------------------------------------------------------------------
class SimplexAlphaGeometry(Manifold):
    """
    Probability simplex Delta^{n-1} with the Fisher metric and the alpha-connection (paper, Sec. 3.2 and App. A.1).

    Tangent vectors are represented as scores: u in T_x Delta iff E_x[u] = sum_i x_i u_i = 0. The metric is the
    Fisher metric rescaled by 1/4, so that x -> sqrt(x) is an isometry onto the unit-sphere orthant (App. A.2).
    The exponential map has a closed form for alpha = -1 (exponential connection, Eq. 31) and alpha = +1 (mixture
    connection, Eq. 30); for alpha = 0 use `PositiveOrthantSphere`.

    With alpha = -1 every tangent vector is mapped inside the open simplex, so the acquisition function can be
    optimized without constraints.
    """

    def __init__(self, n: int, alpha: float = -1.0):
        if n < 2:
            raise ValueError("n must be at least 2.")
        if alpha not in (-1, 1):
            raise ValueError("Closed-form exponential/logarithmic maps are implemented for alpha = -1 and +1; "
                             "use PositiveOrthantSphere for alpha = 0.")
        self.n = n
        self.alpha = alpha
        self.metric_scale = 1 / 4  # metric pulled back from the unit sphere through x -> sqrt(x)
        self.inv_metric_scale = 4
        super().__init__(f"Simplex({n}) with alpha={alpha}", n - 1)

    # --- metric ------------------------------------------------------------------------------------------------------
    def projection(self, X, U):
        """Project U onto T_X = {u : E_X[u] = 0}."""
        return U - np.sum(X * U, axis=-1, keepdims=True)

    def inner_product(self, X, U, V):
        """Rescaled Fisher metric <U, V>_X = 1/4 E_X[U V]."""
        return self.metric_scale * np.sum(X * U * V, axis=-1)

    def norm(self, X, U):
        return np.sqrt(self.inner_product(X, U, U))

    # --- Riemannian gradient and Hessian ------------------------------------------------------------------------------
    def euclidean_to_riemannian_gradient(self, X, egrad):
        """grad F = 4 (DF - E_X[DF]) (score representation, Eq. 27 with the 1/4 metric rescaling)."""
        return self.inv_metric_scale * (egrad - np.sum(X * egrad, axis=-1, keepdims=True))

    def euclidean_to_riemannian_hessian(self, X, egrad, ehess, U):
        """
        alpha-Hessian H^alpha_X F[U] = nabla^(alpha)_U grad F (Eqs. 28-29):
            D_U(grad F) + (1+alpha)/2 U * grad F + (1-alpha)/2 E_X[U * grad F],
        with grad F written without the factor 4, which is applied once to the sum.
        `ehess` is the Euclidean Hessian-vector product D^2 F(X)[U] provided by pymanopt.
        """
        grad_unscaled = egrad - np.sum(X * egrad, axis=-1, keepdims=True)
        first_term = ehess - np.sum(X * ehess, axis=-1, keepdims=True)
        second_term = 0.5 * (1 + self.alpha) * (U * grad_unscaled)
        third_term = 0.5 * (1 - self.alpha) * np.sum(X * U * grad_unscaled, axis=-1, keepdims=True)
        return self.inv_metric_scale * (first_term + second_term + third_term)

    # --- exponential / logarithmic maps -------------------------------------------------------------------------------
    @staticmethod
    def exp_mixture(X, U):
        return X * (1.0 + U)

    @staticmethod
    def log_mixture(X, Y):
        u = Y / X - 1.0
        return u - np.sum(X * u)

    @staticmethod
    def exp_exponential(X, U):
        num = X * np.exp(U)
        return num / np.sum(num, axis=-1, keepdims=True)

    @staticmethod
    def log_exponential(X, Y):
        r = np.log(Y / X)
        return r - np.sum(X * r)

    def exp(self, X, U):
        return self.exp_exponential(X, U) if self.alpha == -1 else self.exp_mixture(X, U)

    def log(self, X, Y):
        return self.log_exponential(X, Y) if self.alpha == -1 else self.log_mixture(X, Y)

    def retraction(self, X, U):
        return self.exp(X, U)

    # --- sampling and utilities ---------------------------------------------------------------------------------------
    def random_point(self, n_samples=None):
        """Uniform random point of the simplex (interior with probability one)."""
        return _random_orthant_point(self.n, 1.0, n_samples) ** 2

    def random_tangent_vector(self, X):
        return self.projection(X, np.random.randn(*X.shape))

    def zero_vector(self, X):
        return np.zeros_like(X)

    def project_point_back(self, point, tol=1e-10):
        return project_to_simplex(point, tol)


# ----------------------------------------------------------------------------------------------------------------------
# Euclidean baselines
# ----------------------------------------------------------------------------------------------------------------------
class EuclideanSimplex(Manifold):
    """Probability simplex as a subset of R^n. Used by the Euclidean baselines for sampling and projection only."""

    def __init__(self, n: int):
        if n < 2:
            raise ValueError("n must be at least 2.")
        self.n = n
        super().__init__(f"Euclidean simplex({n})", n - 1)

    def inner_product(self, X, U, V):
        return np.sum(U * V, axis=-1)

    def norm(self, X, U):
        return np.linalg.norm(U, axis=-1)

    def projection(self, X, U):
        return U - np.mean(U, axis=-1, keepdims=True)

    def random_point(self, n_samples=None):
        """Uniform random point of the simplex."""
        return _random_orthant_point(self.n, 1.0, n_samples) ** 2

    def random_tangent_vector(self, X):
        return self.projection(X, np.random.randn(*X.shape))

    def zero_vector(self, X):
        return np.zeros_like(X)

    def project_point_back(self, point, tol=1e-10):
        return project_to_simplex(point, tol)


class UnitInterval(Euclidean):
    """Euclidean factor [low, high]^n; random points are uniform. Bounds are enforced by the acquisition optimizer."""

    def __init__(self, n: int = 1, low: float = 0.0, high: float = 1.0):
        super().__init__(n)
        self.n = n
        self.low = low
        self.high = high

    def random_point(self):
        return np.random.uniform(self.low, self.high, size=(self.n,)).astype(np.float64)

    def project_point_back(self, point, tol=1e-10):
        return np.clip(np.asarray(point), self.low, self.high)
