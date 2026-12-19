import numpy as np
import torch

from alphagabo.kernels import (
    SimplexRiemannianGaussianKernel, SimplexRiemannianMaternKernel,
    SphereRiemannianGaussianKernel, SphereRiemannianMaternKernel,
)


def _points(n, d):
    np.random.seed(0)
    return torch.tensor(np.random.dirichlet(np.ones(d + 1), size=n))


def test_simplex_kernel_is_pullback_of_sphere_kernel():
    x = _points(7, 4)
    k_simplex = SimplexRiemannianGaussianKernel(dim=4)
    k_sphere = SphereRiemannianGaussianKernel(dim=4)
    k_sphere.lengthscale = k_simplex.lengthscale.detach()
    K1 = k_simplex(x, x).to_dense()
    K2 = k_sphere(torch.sqrt(x), torch.sqrt(x)).to_dense()
    assert torch.allclose(K1, K2)


def test_simplex_kernels_are_psd_and_normalized():
    x = _points(12, 3)
    for k in (SimplexRiemannianGaussianKernel(dim=3), SimplexRiemannianMaternKernel(dim=3, nu=2.5)):
        K = k(x, x).to_dense().detach()
        assert torch.allclose(torch.diagonal(K), torch.ones(12), atol=1e-6)
        assert torch.linalg.eigvalsh(K).min() > -1e-8
