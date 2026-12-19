"""
Astral extension of alpha_{-1}-GaBO.

The exponential connection never reaches the border of the simplex: its exponential map sends every finite tangent
vector to the open simplex. The astral extension adds the points at infinity of the tangent spaces, so that a
coordinate can be sent exactly to zero (score -inf) and an iterate can move between faces of the simplex. The
acquisition function is then optimized with a first-order Riemannian gradient descent that handles infinite
gradient components.

- `AstralSimplexAlphaGeometry`        : simplex with the astral exponential and logarithmic maps (alpha = -1)
- `RiemannianGradientDescent`         : Armijo gradient descent on the astral simplex
- `ProjectedGradientDescentSimplex`   : Euclidean baseline (projected gradient descent on the simplex)
- `joint_optimize_astral`             : multi-start acquisition optimization with one of the two solvers
"""

from alphagabo.astral.manifold import AstralSimplexAlphaGeometry
from alphagabo.astral.optimizers import RiemannianGradientDescent, ProjectedGradientDescentSimplex
from alphagabo.astral.acquisition import joint_optimize_astral

__all__ = ["AstralSimplexAlphaGeometry", "RiemannianGradientDescent", "ProjectedGradientDescentSimplex",
           "joint_optimize_astral"]
