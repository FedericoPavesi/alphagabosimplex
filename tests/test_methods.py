"""Each method on each kind of domain: one acquisition optimization on a GP fitted to a few points."""
import numpy as np
import pytest
import torch
import gpytorch
import botorch
from botorch.acquisition import ExpectedImprovement

from alphagabo.methods import Interval, Simplex, block_slices, flatten_point, make_method

DOMAINS = {
    "simplex": [Simplex(4)],
    "simplex_x_interval": [Simplex(4), Interval(0.0, 1.0)],
    "product_of_simplices": [Simplex(3), Simplex(3)],
}
METHODS = ["alpha_minus1_gabo", "alpha0_gabo", "sphere_eucl_bo", "boris"]


def _check_in_domain(z, domain):
    for block, sl in zip(domain, block_slices(domain)):
        if isinstance(block, Simplex):
            assert abs(z[sl].sum() - 1.0) < 1e-5 and np.all(z[sl] > -1e-6)
        else:
            assert block.low - 1e-6 <= z[sl][0] <= block.high + 1e-6


def _acquisition(method, domain, manifold):
    np.random.seed(0)
    torch.manual_seed(0)
    x = torch.tensor(np.array([flatten_point(manifold.random_point()) for _ in range(6)]))
    z = method.to_domain(x, domain).numpy()
    y = torch.tensor(np.sum((z - 0.3) ** 2, axis=1))
    model = botorch.models.SingleTaskGP(x, y[:, None], covar_module=gpytorch.kernels.ScaleKernel(method.kernel(domain)))
    botorch.fit_gpytorch_model(gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model))
    return ExpectedImprovement(model=model, best_f=y.min(), maximize=False)


@pytest.mark.parametrize("domain_name", sorted(DOMAINS))
@pytest.mark.parametrize("key", METHODS)
def test_acquisition_optimization(key, domain_name):
    domain = DOMAINS[domain_name]
    method = make_method(key, raw_samples=20, num_restarts=2, solver_options={"max_iterations": 20}
                         if "gabo" in key else None)
    manifold = method.manifold(domain)
    acq = _acquisition(method, domain, manifold)
    new_x = method.optimize_acquisition(acq, domain, manifold)
    assert new_x.shape == (1, sum(b.size for b in domain))
    _check_in_domain(method.to_domain(new_x, domain)[0].detach().numpy(), domain)


@pytest.mark.parametrize("key", ["astral_alpha_minus1_gabo", "astral_eucl_bo"])
def test_astral_acquisition_optimization(key):
    domain = [Simplex(4)]
    method = make_method(key, raw_samples=20, num_restarts=2, solver_options={"max_iterations": 20})
    manifold = method.manifold(domain)
    new_x = method.optimize_acquisition(_acquisition(method, domain, manifold), domain, manifold)
    _check_in_domain(new_x[0].detach().numpy(), domain)


@pytest.mark.parametrize("key", METHODS)
def test_ablation_kernel_swap(key):
    """App. B: the other kernel geometry with the method's own acquisition optimizer."""
    domain = [Simplex(4)]
    swapped = "euclidean" if "gabo" in key else "riemannian"
    extra = {"orthant_constraints": False} if key == "alpha0_gabo" else {}
    method = make_method(key, kernel_geometry=swapped, raw_samples=20, num_restarts=2,
                         solver_options={"max_iterations": 20} if "gabo" in key else None, **extra)
    kernel = method.kernel(domain)
    assert isinstance(kernel, gpytorch.kernels.RBFKernel) == (swapped == "euclidean")
    manifold = method.manifold(domain)
    new_x = method.optimize_acquisition(_acquisition(method, domain, manifold), domain, manifold)
    _check_in_domain(method.to_domain(new_x, domain)[0].detach().numpy(), domain)
