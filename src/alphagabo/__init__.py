"""
alpha-GaBO: information-geometric Bayesian optimization over the probability simplex.

Pavesi, Candelieri, Jaquier. "Information Theoretic Bayesian Optimization over the Probability Simplex".

alpha-GaBO extends geometry-aware Bayesian optimization (GaBO, Jaquier et al.) to the probability simplex. The
components inherited from MaternGaBO are vendored in `alphagabo.gabo`.
"""

from alphagabo.methods import (
    Simplex, Interval, Method, METHODS, make_method,
    AlphaMinus1GaBO, Alpha0GaBO, SphereEuclideanBO, BORIS, AstralAlphaMinus1GaBO, AstralEuclideanBO,
)
from alphagabo.bo import run_bo
from alphagabo.manifolds import (
    PositiveOrthantSphere, SimplexAlphaGeometry, EuclideanSimplex, UnitInterval,
    sphere_map, inverse_sphere_map, project_to_simplex,
)
from alphagabo.kernels import SimplexRiemannianGaussianKernel, SimplexRiemannianMaternKernel
from alphagabo.benchmarks import make_benchmark

__version__ = "1.0.0"

__all__ = [
    "Simplex", "Interval", "Method", "METHODS", "make_method",
    "AlphaMinus1GaBO", "Alpha0GaBO", "SphereEuclideanBO", "BORIS", "AstralAlphaMinus1GaBO", "AstralEuclideanBO",
    "run_bo",
    "PositiveOrthantSphere", "SimplexAlphaGeometry", "EuclideanSimplex", "UnitInterval",
    "sphere_map", "inverse_sphere_map", "project_to_simplex",
    "SimplexRiemannianGaussianKernel", "SimplexRiemannianMaternKernel",
    "make_benchmark",
]
