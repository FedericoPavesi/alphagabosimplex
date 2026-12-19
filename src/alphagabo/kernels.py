"""
Riemannian kernels on the probability simplex (paper, Sec. 4.1).

A Matérn (or squared-exponential) kernel on Delta^d is the pullback of the corresponding Riemannian kernel on the
sphere S^d (Borovitskiy et al., 2020) through the sphere map (Eq. 11):

    k^Delta(x, x') = k^S(sqrt(x), sqrt(x')).

The sphere kernels are the ones of MaternGaBO (`alphagabo.gabo.kernel_utils.kernels_sphere`).
"""

import torch

from alphagabo.gabo.kernel_utils.kernels_sphere import (
    SphereRiemannianGaussianKernel,
    SphereRiemannianMaternKernel,
)

__all__ = [
    "SphereRiemannianGaussianKernel",
    "SphereRiemannianMaternKernel",
    "SimplexRiemannianGaussianKernel",
    "SimplexRiemannianMaternKernel",
]


class SimplexRiemannianGaussianKernel(SphereRiemannianGaussianKernel):
    """Riemannian squared-exponential kernel on Delta^dim: pullback of the S^dim kernel through x -> sqrt(x)."""

    def forward(self, x1, x2, diag=False, **params):
        return super().forward(torch.sqrt(x1), torch.sqrt(x2), diag=diag, **params)


class SimplexRiemannianMaternKernel(SphereRiemannianMaternKernel):
    """Riemannian Matérn kernel on Delta^dim: pullback of the S^dim kernel through x -> sqrt(x)."""

    def forward(self, x1, x2, diag=False, **params):
        return super().forward(torch.sqrt(x1), torch.sqrt(x2), diag=diag, **params)
