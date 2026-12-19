"""
First-order solvers for the astral experiments. Both follow the pymanopt `run(problem, x=x0)` convention and return
{"x_best": ndarray, "f_best": float, "trajectory": dict}.

- `RiemannianGradientDescent`: Riemannian gradient descent with Armijo backtracking on `AstralSimplexAlphaGeometry`.
  Infinite components of the Euclidean gradient are turned into infinite scores (+inf gradient: the coordinate is
  sent to zero, -inf gradient: the coordinate is increased), which the astral exponential map can follow.
- `ProjectedGradientDescentSimplex`: Euclidean gradient descent with projection onto the simplex (baseline).
"""

import numpy as np
from pymanopt.optimizers.optimizer import Optimizer

from alphagabo.manifolds import project_to_simplex


def _new_trajectory():
    return {"x": [], "cost": [], "egrad": [], "direction": [], "support": []}


def _store(trajectory, x, cost, egrad, direction):
    trajectory["x"].append(np.copy(x))
    trajectory["cost"].append(float(cost))
    trajectory["egrad"].append(None if egrad is None else np.copy(egrad))
    trajectory["direction"].append(None if direction is None else np.copy(direction))
    trajectory["support"].append(np.asarray(x > 0, dtype=bool))


def _safe_cost(problem, x):
    """Cost value, or +inf if the cost is not finite or cannot be evaluated."""
    try:
        val = float(problem.cost(x))
        return val if np.isfinite(val) else np.inf
    except Exception:
        return np.inf


class RiemannianGradientDescent(Optimizer):

    def __init__(self, step_size=1.0, beta=0.5, max_ls_iter=25, max_iterations=1000, min_gradient_norm=1e-10,
                 verbosity=0):
        super().__init__(max_iterations=max_iterations, verbosity=verbosity)
        self.step_size = step_size
        self.beta = beta
        self.max_ls_iter = max_ls_iter
        self.min_gradient_norm = min_gradient_norm

    @staticmethod
    def _astral_direction(x, egrad, manifold):
        g = np.asarray(egrad, dtype=float)
        d = np.zeros_like(g)
        finite_mask = np.isfinite(g)
        if np.any(finite_mask):
            g_fin = g.copy()
            g_fin[~finite_mask] = 0.0
            d += manifold.euclidean_to_riemannian_gradient(x, g_fin)
        d[np.isposinf(g)] = -np.inf  # cost increases along the coordinate: move it towards zero
        d[np.isneginf(g)] = np.inf   # cost decreases along the coordinate: increase it
        return d

    def run(self, problem, *, x=None):
        manifold = problem.manifold
        x = np.asarray(manifold.random_point() if x is None else x, dtype=float)
        cost_x = _safe_cost(problem, x)
        best_x, best_cost = x.copy(), cost_x
        eta = self.step_size

        trajectory = _new_trajectory()
        _store(trajectory, x, cost_x, None, None)

        for k in range(self._max_iterations):
            try:
                egrad = np.asarray(problem.euclidean_gradient(x), dtype=float)
            except Exception as err:
                if self._verbosity >= 1:
                    print(f"[RGD] gradient failed: {err}")
                break

            d = self._astral_direction(x, egrad, manifold)
            finite_dir = d[np.isfinite(d)]
            dir_norm = np.linalg.norm(finite_dir) if finite_dir.size > 0 else np.inf
            if self._verbosity >= 2:
                print(f"[RGD] iter={k:4d} f={cost_x:.6e} |dir|={dir_norm:.6e}")
            if np.isfinite(dir_norm) and dir_norm < self.min_gradient_norm:
                break

            # Armijo backtracking (accept any non-increasing finite step)
            accepted = False
            eta_trial = eta
            for _ in range(self.max_ls_iter):
                x_new = manifold.exp(x, -eta_trial * d)
                cost_new = _safe_cost(problem, x_new)
                if np.isfinite(cost_new) and cost_new <= cost_x:
                    accepted = True
                    break
                eta_trial *= self.beta
            if not accepted:
                break

            x, cost_x = x_new, cost_new
            eta = min(eta_trial / self.beta, self.step_size)
            if cost_x < best_cost:
                best_cost, best_x = cost_x, x.copy()
            _store(trajectory, x, cost_x, egrad, d)

        return {"x_best": best_x, "f_best": best_cost, "trajectory": trajectory}


class ProjectedGradientDescentSimplex:

    def __init__(self, step_size=1.0, beta=0.5, max_ls_iter=25, max_iterations=1000, min_gradient_norm=1e-10,
                 verbosity=0):
        self.step_size = step_size
        self.beta = beta
        self.max_ls_iter = max_ls_iter
        self._max_iterations = max_iterations
        self.min_gradient_norm = min_gradient_norm
        self._verbosity = verbosity

    @staticmethod
    def _project(v):
        w = project_to_simplex(np.asarray(v, dtype=float)[None], tol=-1.0)[0]
        s = w.sum()
        return np.ones_like(w) / len(w) if s <= 0.0 else w / s

    def run(self, problem, *, x=None, **kwargs):
        manifold = problem.manifold
        x = self._project(manifold.random_point() if x is None else x)
        cost_x = float(problem.cost(x))
        best_x, best_cost = x.copy(), cost_x
        eta = self.step_size

        trajectory = _new_trajectory()
        _store(trajectory, x, cost_x, None, None)

        for k in range(self._max_iterations):
            egrad = np.asarray(problem.euclidean_gradient(x), dtype=float)
            # projected gradient: (P(x - eta g) - x) / eta
            pg_norm = np.linalg.norm((self._project(x - eta * egrad) - x) / eta)
            if self._verbosity >= 2:
                print(f"[PGD] iter={k:4d} f={cost_x:.6e} |pg|={pg_norm:.6e} eta={eta:.3e}")
            if pg_norm < self.min_gradient_norm:
                break

            accepted = False
            eta_trial = eta
            for _ in range(self.max_ls_iter):
                x_new = self._project(x - eta_trial * egrad)
                cost_new = float(problem.cost(x_new))
                if cost_new <= cost_x:
                    accepted = True
                    break
                eta_trial *= self.beta
            if not accepted:
                break

            direction = x_new - x
            x, cost_x = x_new, cost_new
            eta = min(eta_trial / self.beta, self.step_size)
            if cost_x < best_cost:
                best_cost, best_x = cost_x, x.copy()
            _store(trajectory, x, cost_x, egrad, direction)

        return {"x_best": best_x, "f_best": best_cost, "trajectory": trajectory}
