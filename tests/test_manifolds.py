import numpy as np
import pytest

from alphagabo.manifolds import (
    EuclideanSimplex, PositiveOrthantSphere, SimplexAlphaGeometry, project_to_simplex, sphere_map,
)
from alphagabo.utils import seed_value


def test_seed_protocol():
    rng = np.random.RandomState(1234)
    seeds = rng.randint(0, 2 ** 16, size=100)
    assert all(seed_value(i) == seeds[i] for i in range(100))


@pytest.mark.parametrize("n", [3, 6, 11])
def test_random_points(n):
    np.random.seed(0)
    assert np.isclose(SimplexAlphaGeometry(n).random_point().sum(), 1.0)
    assert np.isclose(EuclideanSimplex(n).random_point().sum(), 1.0)
    s = PositiveOrthantSphere(n).random_point()
    assert np.isclose(np.linalg.norm(s), 1.0) and np.all(s >= 0)


def test_same_initial_design_across_coordinates():
    # The sphere and simplex methods draw the same uniform simplex points from the same seed
    np.random.seed(1)
    x = SimplexAlphaGeometry(5).random_point()
    np.random.seed(1)
    s = PositiveOrthantSphere(5).random_point()
    assert np.allclose(s ** 2, x)


def test_exponential_connection_maps():
    np.random.seed(2)
    M = SimplexAlphaGeometry(6, alpha=-1)
    x = M.random_point()
    u = 3.0 * M.random_tangent_vector(x)
    y = M.exp(x, u)
    assert np.isclose(y.sum(), 1.0) and np.all(y > 0)
    assert np.allclose(M.log(x, y), u)
    assert np.isclose(np.sum(x * u), 0.0)  # tangent vectors are centred scores


def test_riemannian_gradient_matches_sphere():
    # The rescaled Fisher metric makes x -> sqrt(x) an isometry: norms of gradients agree
    np.random.seed(3)
    M, S = SimplexAlphaGeometry(5), PositiveOrthantSphere(5)
    x = M.random_point()
    s = sphere_map(x)
    a = np.random.randn(5)
    egrad_x = a / (2 * s)          # gradient of F(x) = G(sqrt(x)) with DG = a
    rg = M.euclidean_to_riemannian_gradient(x, egrad_x)
    rg_s = S.euclidean_to_riemannian_gradient(s, a)
    assert np.isclose(M.norm(x, rg), S.norm(s, rg_s))


def test_projection_to_simplex():
    np.random.seed(4)
    X = np.random.randn(10, 5)
    P = project_to_simplex(X)
    assert np.allclose(P.sum(axis=1), 1.0) and np.all(P >= 0)
    x = np.random.dirichlet(np.ones(5))
    assert np.allclose(project_to_simplex(x[None]), x)
