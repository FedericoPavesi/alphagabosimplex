"""Two BO iterations per method on Ackley over Delta^2 (smoke test, not an experiment of the paper)."""
import numpy as np
import pytest

from alphagabo import Simplex, make_benchmark, make_method, run_bo


@pytest.mark.parametrize("key", ["alpha_minus1_gabo", "alpha0_gabo", "sphere_eucl_bo", "boris",
                                 "astral_alpha_minus1_gabo", "astral_eucl_bo"])
def test_run_bo(key):
    f = make_benchmark("Ackley", 3)
    method = make_method(key, raw_samples=20, num_restarts=2)
    res = run_bo(lambda z: f(z)[0], [Simplex(3)], method, n_iter=2, n_init=3, seed_id=0, verbose=False)
    assert not res["failed"], res["error_message"]
    assert len(res["y_eval"]) == 5 and len(res["best_f_hist"]) == 5
    assert np.allclose(np.sum(res["z_eval"], axis=1), 1.0, atol=1e-5)
    assert np.all(np.diff(res["best_f_hist"]) <= 0)
