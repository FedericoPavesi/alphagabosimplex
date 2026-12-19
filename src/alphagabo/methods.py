"""
Search domains and BO methods.

A search domain is a list of blocks: `Simplex(n)` (the simplex Delta^{n-1} in R^n) and `Interval(low, high)`.
Points of the domain are the concatenation of the blocks, e.g. Delta^6 x [0, 1] has 8 coordinates.

A method decides, for each block, in which coordinates the BO runs (simplex coordinates, or sphere coordinates
s = sqrt(x)), which kernel the GP uses and how the acquisition function is optimized:

| method                | coordinates | kernel                              | acquisition optimizer                          |
|-----------------------|-------------|-------------------------------------|------------------------------------------------|
| `alpha_minus1_gabo`   | simplex     | Riemannian kernel on Delta^d        | Riemannian trust regions, exponential connection|
| `alpha0_gabo`         | sphere      | Riemannian kernel on S^d            | trust regions constrained to the orthant        |
| `sphere_eucl_bo`      | sphere      | Euclidean (RBF / Matérn)            | SLSQP with ||s|| = 1                            |
| `boris`               | simplex     | Euclidean (RBF / Matérn)            | SLSQP with sum(x) = 1                           |
| `astral_alpha_minus1_gabo` / `astral_eucl_bo`: see `alphagabo.astral`                                                 |

Interval blocks always use a Euclidean RBF kernel and are kept in [low, high] by the acquisition optimizer.

`kernel_geometry` swaps the kernel of a method while keeping its acquisition optimizer (ablation of App. B):
"riemannian" uses the Riemannian kernel in the method's coordinates, "euclidean" the Euclidean RBF / Matérn kernel.
"""

from dataclasses import dataclass
from typing import List, Sequence, Union

import numpy as np
import torch
import gpytorch
import pymanopt
from pymanopt.manifolds import Product

from alphagabo.manifolds import (
    EuclideanSimplex, PositiveOrthantSphere, SimplexAlphaGeometry, UnitInterval, project_to_simplex,
)
from alphagabo.kernels import (
    SimplexRiemannianGaussianKernel, SimplexRiemannianMaternKernel,
    SphereRiemannianGaussianKernel, SphereRiemannianMaternKernel,
)
from alphagabo.gabo.manifold_optimization.manifold_optimize import joint_optimize_manifold
from alphagabo.gabo.manifold_optimization.robust_trust_regions import TrustRegions
from alphagabo.gabo.manifold_optimization.constrained_trust_regions import StrictConstrainedTrustRegions
from alphagabo.gabo.euclidean_optimization.euclidean_constrained_optimize import joint_optimize
from alphagabo.utils import get_device


# ----------------------------------------------------------------------------------------------------------------------
# Domain
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Simplex:
    """Probability simplex Delta^{n-1} = {x in R^n : x_i >= 0, sum_i x_i = 1}."""
    n: int

    @property
    def size(self):
        return self.n


@dataclass(frozen=True)
class Interval:
    """Interval [low, high] (one coordinate)."""
    low: float = 0.0
    high: float = 1.0

    @property
    def size(self):
        return 1


Block = Union[Simplex, Interval]


def block_slices(domain: Sequence[Block]) -> List[slice]:
    slices, start = [], 0
    for block in domain:
        slices.append(slice(start, start + block.size))
        start += block.size
    return slices


def domain_size(domain: Sequence[Block]) -> int:
    return sum(block.size for block in domain)


def flatten_point(point) -> np.ndarray:
    """Points of pymanopt product manifolds are lists of arrays: concatenate them."""
    return np.concatenate(point) if isinstance(point, (list, tuple)) else np.asarray(point)


# ----------------------------------------------------------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------------------------------------------------------
class Method:
    """Base class. Subclasses define the coordinates, the manifold, the kernel and the acquisition optimizer."""

    key = None
    label = None
    coordinates = "simplex"  # "simplex" or "sphere"
    default_kernel_geometry = None  # "riemannian" or "euclidean", set by each method

    def __init__(self, kernel: str = "gaussian", nu: float = 2.5, num_restarts: int = 5, raw_samples: int = 100,
                 solver_options: dict = None, kernel_geometry: str = None):
        """
        :param kernel: "gaussian" (squared exponential) or "matern"
        :param nu: smoothness of the Matérn kernel
        :param num_restarts: number of restarts of the acquisition optimizer
        :param raw_samples: number of random samples used to choose the restarts
        :param solver_options: options passed to the acquisition solver (e.g. max_iterations)
        :param kernel_geometry: "riemannian" or "euclidean" kernel on the simplex blocks (default: the method's own)
        """
        if kernel not in ("gaussian", "matern"):
            raise ValueError("kernel must be 'gaussian' or 'matern'")
        kernel_geometry = kernel_geometry or self.default_kernel_geometry
        if kernel_geometry not in ("riemannian", "euclidean"):
            raise ValueError("kernel_geometry must be 'riemannian' or 'euclidean'")
        self.kernel_geometry = kernel_geometry
        self.kernel_name = kernel
        self.nu = nu
        self.num_restarts = num_restarts
        self.raw_samples = raw_samples
        self.solver_options = dict(solver_options or {})

    # --- coordinates -------------------------------------------------------------------------------------------------
    def to_domain(self, x: torch.Tensor, domain: Sequence[Block]) -> torch.Tensor:
        """Map search coordinates to domain coordinates (sphere coordinates are squared back to the simplex)."""
        if self.coordinates == "simplex":
            return x
        parts = [x[..., sl] ** 2 if isinstance(block, Simplex) else x[..., sl]
                 for block, sl in zip(domain, block_slices(domain))]
        return torch.cat(parts, dim=-1)

    # --- manifold ----------------------------------------------------------------------------------------------------
    def block_manifold(self, block: Block):
        raise NotImplementedError

    def manifold(self, domain: Sequence[Block]):
        factors = [UnitInterval(1, block.low, block.high) if isinstance(block, Interval) else self.block_manifold(block)
                   for block in domain]
        return factors[0] if len(factors) == 1 else Product(factors)

    # --- kernel ------------------------------------------------------------------------------------------------------
    def block_kernel(self, block: Simplex, **kwargs):
        """Kernel of a simplex block, in the method's coordinates."""
        if self.kernel_geometry == "euclidean":
            if self.kernel_name == "gaussian":
                return gpytorch.kernels.RBFKernel(**kwargs)
            return gpytorch.kernels.MaternKernel(nu=self.nu, **kwargs)
        dim = self._sphere_dim(block)
        if self.coordinates == "simplex":
            gaussian, matern = SimplexRiemannianGaussianKernel, SimplexRiemannianMaternKernel
        else:
            gaussian, matern = SphereRiemannianGaussianKernel, SphereRiemannianMaternKernel
        if self.kernel_name == "gaussian":
            return gaussian(dim=dim, **kwargs)
        return matern(dim=dim, nu=self.nu, nu_prior=gpytorch.priors.GammaPrior(2.0, 0.1), **kwargs)

    @staticmethod
    def _sphere_dim(block: Simplex) -> int:
        """A block with n components lives on S^{n-1}: the sphere kernel uses the intrinsic dimension n - 1."""
        return block.n - 1

    def kernel(self, domain: Sequence[Block]) -> gpytorch.kernels.Kernel:
        """Base kernel (without output scale): product of one kernel per block."""
        if len(domain) == 1:
            return self.block_kernel(domain[0])
        kernels = []
        for block, sl in zip(domain, block_slices(domain)):
            active_dims = torch.tensor(list(range(sl.start, sl.stop)))
            if isinstance(block, Interval):
                kernels.append(gpytorch.kernels.RBFKernel(active_dims=active_dims))
            else:
                kernels.append(self.block_kernel(block, active_dims=active_dims))
        return gpytorch.kernels.ProductKernel(*kernels)

    # --- acquisition optimization ------------------------------------------------------------------------------------
    def optimize_acquisition(self, acq_function, domain: Sequence[Block], manifold) -> torch.Tensor:
        """Return the maximizer (1 x D tensor, search coordinates) of the acquisition function."""
        raise NotImplementedError


def _coordinate_bounds(manifold, b, i, low, high):
    """pymanopt functions x_i - low >= 0 and high - x_i >= 0 for coordinate i of factor b."""
    @pymanopt.function.pytorch(manifold)
    def lower(*xs):
        return xs[b][i] - low

    @pymanopt.function.pytorch(manifold)
    def upper(*xs):
        return high - xs[b][i]

    return [{"type": "ineq", "fun": lower}, {"type": "ineq", "fun": upper}]


def _box_constraints(manifold, domain, simplex_blocks: bool, interval_blocks: bool):
    """Inequality constraints low <= x_i <= high for the selected blocks, as pymanopt functions of the manifold."""
    constraints = []
    for b, block in enumerate(domain):
        if isinstance(block, Simplex) and not simplex_blocks:
            continue
        if isinstance(block, Interval) and not interval_blocks:
            continue
        low, high = (0.0, 1.0) if isinstance(block, Simplex) else (block.low, block.high)
        for i in range(block.size):
            constraints += _coordinate_bounds(manifold, b, i, low, high)
    return constraints


class _GaBO(Method):
    """Riemannian kernel + Riemannian trust regions."""

    default_kernel_geometry = "riemannian"
    simplex_constraints = False

    def optimize_acquisition(self, acq_function, domain, manifold):
        has_interval = any(isinstance(block, Interval) for block in domain)
        if self.simplex_constraints or has_interval:
            constraints = _box_constraints(manifold, domain, simplex_blocks=self.simplex_constraints,
                                           interval_blocks=True)
            options = {"max_iterations": 200, "min_gradient_norm": 1e-6, "verbosity": 0, **self.solver_options}
            solver = StrictConstrainedTrustRegions(**options)
        else:
            constraints = None
            options = {"max_iterations": 200, "verbosity": 0, **self.solver_options}
            solver = TrustRegions(**options)
        return joint_optimize_manifold(acq_function, manifold, solver, q=1, num_restarts=self.num_restarts,
                                       raw_samples=self.raw_samples, inequality_constraints=constraints)


class AlphaMinus1GaBO(_GaBO):
    """alpha_{-1}-GaBO: exponential connection on the simplex, unconstrained acquisition optimization."""

    key = "alpha_minus1_gabo"
    label = r"$\alpha_{-1}$-GaBO"
    coordinates = "simplex"

    def block_manifold(self, block):
        return SimplexAlphaGeometry(block.n, alpha=-1)


class Alpha0GaBO(_GaBO):
    """alpha_0-GaBO: Levi-Civita connection, i.e. GaBO on the positive orthant of the sphere (via the sphere map)."""

    key = "alpha0_gabo"
    label = r"$\alpha_0$-GaBO"
    coordinates = "sphere"

    def __init__(self, *args, orthant_constraints: bool = True, **kwargs):
        """
        :param orthant_constraints: constrain the trust regions to the positive orthant (0 <= s_i <= 1). The ablation
            of App. B runs the sphere with the Euclidean kernel without these constraints.
        """
        super().__init__(*args, **kwargs)
        self.simplex_constraints = orthant_constraints

    def block_manifold(self, block):
        return PositiveOrthantSphere(block.n)


class _EuclideanBO(Method):
    """Euclidean kernel + SLSQP constrained to the domain."""

    default_kernel_geometry = "euclidean"

    def __init__(self, *args, project_candidates: bool = False, **kwargs):
        """:param project_candidates: project the SLSQP solutions back onto the domain (used in the robotics runs)"""
        super().__init__(*args, **kwargs)
        self.project_candidates = project_candidates

    def _scipy_constraints(self, domain):
        constraints = []
        for block, sl in zip(domain, block_slices(domain)):
            low, high = (0.0, 1.0) if isinstance(block, Simplex) else (block.low, block.high)
            for i in range(sl.start, sl.stop):
                constraints.append({"type": "ineq", "fun": lambda x, i=i, low=low: x[i] - low})
                constraints.append({"type": "ineq", "fun": lambda x, i=i, high=high: high - x[i]})
        for block, sl in zip(domain, block_slices(domain)):
            if isinstance(block, Simplex):
                if self.coordinates == "sphere":
                    constraints.append({"type": "eq", "fun": lambda x, sl=sl: np.linalg.norm(x[sl]) - 1.})
                else:
                    constraints.append({"type": "eq", "fun": lambda x, sl=sl: np.linalg.norm(np.sqrt(x[sl])) - 1.})
        return constraints

    def _initial_samples_on_domain(self, domain):
        """Map Sobol samples of the bounding box onto the domain: L2 normalization (then squaring in simplex coords)."""
        def post_processing(x):
            parts = []
            for block, sl in zip(domain, block_slices(domain)):
                xb = x[..., sl]
                if isinstance(block, Simplex):
                    xb = xb / torch.norm(xb, dim=-1, keepdim=True)
                    if self.coordinates == "simplex":
                        xb = xb ** 2
                parts.append(xb)
            return torch.cat(parts, dim=-1)
        return post_processing

    def _projection(self, domain):
        def project(candidates):
            x = candidates.detach().cpu().numpy()
            parts = []
            for block, sl in zip(domain, block_slices(domain)):
                xb = x[..., sl]
                if isinstance(block, Interval):
                    parts.append(np.clip(xb, block.low, block.high))
                elif self.coordinates == "sphere":
                    parts.append(PositiveOrthantSphere(block.n).project_point_back(xb))
                else:
                    parts.append(project_to_simplex(xb))
            return torch.from_numpy(np.concatenate(parts, axis=-1)).to(candidates)
        return project

    def optimize_acquisition(self, acq_function, domain, manifold):
        lows, highs = [], []
        for block in domain:
            low, high = (0.0, 1.0) if isinstance(block, Simplex) else (block.low, block.high)
            lows += [low] * block.size
            highs += [high] * block.size
        device = get_device()
        bounds = torch.stack([torch.tensor(lows, dtype=torch.float64), torch.tensor(highs, dtype=torch.float64)])
        return joint_optimize(acq_function, bounds=bounds.to(device), q=1, num_restarts=self.num_restarts,
                              raw_samples=self.raw_samples, options=self.solver_options or None,
                              constraints=self._scipy_constraints(domain),
                              post_processing_init=self._initial_samples_on_domain(domain),
                              project_candidates=self._projection(domain) if self.project_candidates else None)


class SphereEuclideanBO(_EuclideanBO):
    """Euclidean BO on the positive orthant of the sphere (via the sphere map), constrained to ||s|| = 1."""

    key = "sphere_eucl_bo"
    label = r"$\mathbb{S}^d$-Eucl. BO"
    coordinates = "sphere"

    def block_manifold(self, block):
        return PositiveOrthantSphere(block.n)


class BORIS(_EuclideanBO):
    """Euclidean BO on the simplex constrained to sum(x) = 1 (BORIS, Candelieri et al., 2023, with Euclidean norm)."""

    key = "boris"
    label = "BORIS"
    coordinates = "simplex"

    def block_manifold(self, block):
        return EuclideanSimplex(block.n)


# ----------------------------------------------------------------------------------------------------------------------
# Astral extension (single simplex block)
# ----------------------------------------------------------------------------------------------------------------------
class _AstralMethod(Method):
    coordinates = "simplex"

    def block_manifold(self, block):
        from alphagabo.astral import AstralSimplexAlphaGeometry
        return AstralSimplexAlphaGeometry(block.n, alpha=-1)

    def manifold(self, domain):
        if len(domain) != 1 or not isinstance(domain[0], Simplex):
            raise ValueError("The astral methods support a single simplex block.")
        return self.block_manifold(domain[0])

    def make_solver(self):
        raise NotImplementedError

    def optimize_acquisition(self, acq_function, domain, manifold):
        from alphagabo.astral import joint_optimize_astral
        return joint_optimize_astral(acq_function, manifold, self.make_solver(), num_restarts=self.num_restarts,
                                     raw_samples=self.raw_samples)


class AstralAlphaMinus1GaBO(_AstralMethod):
    """alpha_{-1}-GaBO on the astral simplex: Riemannian gradient descent that can reach the faces of the simplex."""

    key = "astral_alpha_minus1_gabo"
    label = r"astral $\alpha_{-1}$-GaBO"
    default_kernel_geometry = "riemannian"

    def make_solver(self):
        from alphagabo.astral import RiemannianGradientDescent
        options = {"max_iterations": 200, "min_gradient_norm": 1e-88, "verbosity": 0, **self.solver_options}
        return RiemannianGradientDescent(**options)


class AstralEuclideanBO(_AstralMethod):
    """Euclidean kernel + projected gradient descent on the simplex (baseline of the astral experiment)."""

    key = "astral_eucl_bo"
    label = "Eucl. BO (projected GD)"
    default_kernel_geometry = "euclidean"

    def make_solver(self):
        from alphagabo.astral import ProjectedGradientDescentSimplex
        options = {"step_size": 1.0, "beta": 0.5, "max_ls_iter": 25, "max_iterations": 200,
                   "min_gradient_norm": 1e-88, "verbosity": 0, **self.solver_options}
        return ProjectedGradientDescentSimplex(**options)


METHODS = {cls.key: cls for cls in (AlphaMinus1GaBO, Alpha0GaBO, SphereEuclideanBO, BORIS,
                                     AstralAlphaMinus1GaBO, AstralEuclideanBO)}


def make_method(key: str, **kwargs) -> Method:
    if key not in METHODS:
        raise ValueError(f"Unknown method {key!r}; available: {sorted(METHODS)}")
    return METHODS[key](**kwargs)
