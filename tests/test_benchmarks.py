import numpy as np
import pytest

from alphagabo.benchmarks import BENCHMARKS, make_benchmark


@pytest.mark.parametrize("name", sorted(BENCHMARKS))
@pytest.mark.parametrize("d", [2, 5, 10])
def test_minimum_at_base(name, d):
    f = make_benchmark(name, d + 1)
    np.random.seed(0)
    x = np.random.dirichlet(np.ones(d + 1), size=200)
    _, f_star = f.optimum
    assert abs(f_star) < 1e-6
    assert np.all(f(x) >= f_star - 1e-9)


def test_base_on_the_border():
    base = np.array([0.5, 0.5, 0.0, 0.0])
    f = make_benchmark("Ackley", 4, base=base)
    assert abs(f.optimum[1]) < 1e-6
