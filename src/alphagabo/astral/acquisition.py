"""Multi-start acquisition optimization for the astral experiments (adapted from MaternGaBO's manifold_optimize)."""

import warnings

import numpy as np
import torch
import pymanopt
from pymanopt import Problem
from botorch.acquisition.utils import is_nonnegative
from botorch.exceptions import BadInitialCandidatesWarning
from botorch.generation import get_best_candidates
from botorch.optim.initializers import initialize_q_batch, initialize_q_batch_nonneg

from alphagabo.utils import get_device


def _initial_conditions(acq_function, manifold, num_restarts, raw_samples):
    """Random points of the manifold scored with the acquisition function; NaN/inf scores are treated as very low."""
    device = get_device()
    init_func = initialize_q_batch_nonneg if is_nonnegative(acq_function) else initialize_q_batch
    factor, max_factor = 1, 5
    while factor < max_factor:
        with warnings.catch_warnings(record=True) as ws:
            samples = [manifold.random_point() for _ in range(raw_samples * factor)]
            X_rnd = torch.cat([torch.from_numpy(p)[None, None] for p in samples]).to(device)
            with torch.no_grad():
                Y_rnd = acq_function(X_rnd).to(X_rnd)
                Y_rnd = torch.nan_to_num(Y_rnd, nan=-1e30, posinf=-1e30, neginf=-1e30)
            batch = init_func(X=X_rnd, Y=Y_rnd, n=num_restarts)
            batch = torch.squeeze(batch).cpu().detach().numpy()
            if not any(issubclass(w.category, BadInitialCandidatesWarning) for w in ws):
                return batch
            factor += 1
    warnings.warn("Unable to find non-zero acquisition function values - initial conditions are being selected "
                  "randomly.", BadInitialCandidatesWarning)
    return batch


def joint_optimize_astral(acq_function, manifold, solver, num_restarts=5, raw_samples=100, return_trajectories=False):
    """
    Maximize the acquisition function on `manifold` from `num_restarts` starting points with `solver`
    (`RiemannianGradientDescent` or `ProjectedGradientDescentSimplex`).

    :return: best candidate (1 x d tensor), and the solver trajectories if `return_trajectories`
    """
    device = get_device()
    x0 = _initial_conditions(acq_function, manifold, num_restarts, raw_samples)

    @pymanopt.function.pytorch(manifold)
    def cost(x):
        x_requires_grad = x.requires_grad
        loss = -acq_function(x.reshape(1, -1).to(device)).sum()
        return loss if x_requires_grad else loss.detach().cpu()

    problem = Problem(manifold=manifold, cost=cost)

    candidates = torch.zeros((x0.shape[0], 1) + x0.shape[1:], dtype=torch.float64)
    trajectories = []
    for i in range(x0.shape[0]):
        result = solver.run(problem, x=x0[i])
        candidates[i] = torch.tensor(np.asarray(result["x_best"])[None], dtype=torch.float64)
        trajectories.append(result["trajectory"])

    candidates = candidates.to(device)
    best = get_best_candidates(batch_candidates=candidates, batch_values=acq_function(candidates))
    return (best, trajectories) if return_trajectories else best
