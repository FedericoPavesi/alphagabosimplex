"""
Minimal example: minimize a black-box function of a probability vector with alpha-GaBO.

    python examples/quickstart.py
"""

import numpy as np
import torch

from alphagabo import Interval, Simplex, make_method, run_bo

torch.set_default_dtype(torch.float64)

# Black-box objective on the simplex Delta^4 (5 weights summing to one): KL divergence from a target mixture.
target = np.array([0.5, 0.3, 0.1, 0.1, 0.0])


def objective(z):
    z = np.clip(z, 1e-12, None)
    return float(np.sum(target * np.log(np.clip(target, 1e-12, None) / z)))


result = run_bo(objective, domain=[Simplex(5)], method=make_method("alpha_minus1_gabo"), n_iter=20, seed_id=0)
print("best value:", result["best_f_hist"][-1])
print("best point:", np.round(result["best_z"], 3))

# Mixed domain: a probability vector and a scalar in [0, 1] (as in the concrete experiment), with alpha_0-GaBO.


def mixed_objective(z):
    weights, t = z[:3], z[3]
    return float(np.sum((weights - [0.2, 0.3, 0.5]) ** 2) + (t - 0.7) ** 2)


result = run_bo(mixed_objective, domain=[Simplex(3), Interval(0.0, 1.0)], method=make_method("alpha0_gabo"),
                n_iter=15, seed_id=0, verbose=False)
print("mixed domain, best value:", result["best_f_hist"][-1], "at", np.round(result["best_z"], 3))
