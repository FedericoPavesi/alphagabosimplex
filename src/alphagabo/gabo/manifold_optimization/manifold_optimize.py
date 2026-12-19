"""
This file is part of the MaternGaBO library.
Authors: Noemie Jaquier and Leonel Rozo, 2021
License: MIT
Contact: noemie.jaquier@kit.edu, leonel.rozo@de.bosch.com

The functions of this file are based on the function of botorch (in botorch.optim).

Vendored in alphagabo and ported to pymanopt 2.2 (see alphagabo/gabo/NOTICE.md).
"""

import warnings
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import torch
from torch import Tensor

import pymanopt
from pymanopt import Problem
from pymanopt.manifolds.manifold import Manifold
from pymanopt.manifolds.product import Product
from pymanopt.optimizers.optimizer import Optimizer

from botorch.acquisition import AcquisitionFunction
from botorch.acquisition.analytic import AnalyticAcquisitionFunction
from botorch.acquisition.utils import is_nonnegative
from botorch.exceptions import BadInitialCandidatesWarning
from botorch.generation import get_best_candidates
from botorch.optim.initializers import initialize_q_batch, initialize_q_batch_nonneg

from alphagabo.utils import get_device


# This function is based on the botorch.optim.joint_optimize function of botorch.
def joint_optimize_manifold(
    acq_function: AcquisitionFunction,
    manifold: Manifold,
    solver: Optimizer,
    q: int,
    num_restarts: int,
    raw_samples: int,
    options: Optional[Dict[str, Union[bool, float, int]]] = None,
    inequality_constraints: Optional[List[dict]] = None,
    equality_constraints: Optional[List[dict]] = None,
) -> Tensor:
    """
    Generate a candidate via multi-start optimization of the acquisition function on a manifold.

    :param acq_function: the acquisition function
    :param manifold: the manifold in which the optimization takes place (pymanopt manifold)
    :param solver: pymanopt solver used for each restart
    :param q: number of candidates (only q=1 is supported)
    :param num_restarts: number of starting points for multistart acquisition function optimization
    :param raw_samples: number of random samples among which the starting points are selected
    :param options: options for candidate generation
    :param inequality_constraints: list of {'type': 'ineq', 'fun': pymanopt function}, satisfied if >= 0
    :param equality_constraints: list of {'type': 'eq', 'fun': pymanopt function}, satisfied if = 0
    :return: a `q x d` tensor of generated candidates
    """
    options = options or {}
    batch_initial_conditions = gen_batch_initial_conditions_manifold(
        acq_function=acq_function, manifold=manifold,
        q=None if isinstance(acq_function, AnalyticAcquisitionFunction) else q,
        num_restarts=num_restarts, raw_samples=raw_samples, options=options,
    )

    batch_limit = options.get("batch_limit", num_restarts)
    batch_candidates_list = []
    batch_acq_values_list = []
    start_idx = 0
    while start_idx < num_restarts:
        end_idx = min(start_idx + batch_limit, num_restarts)
        batch_candidates_curr, batch_acq_values_curr = gen_candidates_manifold(
            initial_conditions=batch_initial_conditions[start_idx:end_idx],
            acquisition_function=acq_function, manifold=manifold, solver=solver,
            inequality_constraints=inequality_constraints,
            equality_constraints=equality_constraints,
        )
        batch_candidates_list.append(batch_candidates_curr)
        batch_acq_values_list.append(batch_acq_values_curr)
        start_idx += batch_limit

    batch_candidates = torch.cat(batch_candidates_list)
    batch_acq_values = torch.cat(batch_acq_values_list)
    return get_best_candidates(batch_candidates=batch_candidates, batch_values=batch_acq_values)


# This function is based on the botorch.gen.gen_candidates_scipy
def gen_candidates_manifold(
        initial_conditions,
        acquisition_function: AcquisitionFunction,
        manifold: Manifold,
        solver: Optimizer,
        inequality_constraints: Optional[List[dict]] = None,
        equality_constraints: Optional[List[dict]] = None,
):
    """
    Run the manifold solver from each initial condition.

    :return: 2-element tuple containing the candidates and their acquisition values
    """
    device = get_device()
    x0 = initial_conditions

    @pymanopt.function.pytorch(manifold)
    def cost(*x):
        x_requires_grad = any(xi.requires_grad for xi in x)
        x = torch.cat(x)
        x = x.reshape(1, -1).to(device)
        loss = -acquisition_function(x).sum()
        # pymanopt evaluates the cost with `.numpy()`: return a detached CPU value on that path, and keep the
        # autograd graph when pymanopt differentiates (gradient / Hessian-vector products).
        return loss if x_requires_grad else loss.detach().cpu()

    # Define precon for the problem to avoid numerical issues
    # This precon can be removed if the condition Hd==0 is checked before lines 451-5 in TrustRegions.
    def precon(x, d):
        if isinstance(d, list) or isinstance(d, tuple):
            if np.sum(np.concatenate(d)) == 0.:
                for di in d:
                    di += 1e-30
        elif np.sum(d) == 0.:
            d += 1e-30
        return d

    problem = Problem(manifold=manifold, cost=cost, preconditioner=precon)

    # Solve problem on the manifold for each of the initial conditions
    if isinstance(x0, list):
        nb_initial_conditions = len(x0)
        dim_x = np.concatenate(x0[0]).shape[0]
        candidates = torch.zeros((nb_initial_conditions, 1, dim_x), dtype=torch.float64)
    else:
        nb_initial_conditions = x0.shape[0]
        candidates = torch.zeros(((nb_initial_conditions, 1) + x0.shape[1:]), dtype=torch.float64)

    # TODO this does not handle the case where q!=1
    for i in range(nb_initial_conditions):
        if equality_constraints is not None or inequality_constraints is not None:
            opt_x = solver.run(problem, x=x0[i],
                               eq_constraints=equality_constraints, ineq_constraints=inequality_constraints)
        else:
            opt_x = solver.run(problem, x=x0[i])

        if isinstance(opt_x, list) or isinstance(opt_x, tuple):
            opt_x = np.concatenate(opt_x)

        candidates[i] = torch.tensor(opt_x[None])

    candidates = candidates.to(device)
    batch_acquisition = acquisition_function(candidates)
    return candidates, batch_acquisition


# This function is based on the botorch.optim.gen_batch_initial_conditions function.
def gen_batch_initial_conditions_manifold(
    acq_function: AcquisitionFunction,
    manifold: Manifold,
    q: int,
    num_restarts: int,
    raw_samples: int,
    options: Optional[Dict[str, Union[bool, float, int]]] = None,
    post_processing_manifold: Optional[Callable[[Tensor], Tensor]] = None,
):
    """
    Generate a batch of initial conditions for random-restart optimization: random points on the manifold are scored
    with the acquisition function and `num_restarts` of them are selected with botorch's heuristic.

    :return: a `num_restarts x d` array of initial conditions (a list of point lists for product manifolds)
    """
    device = get_device()
    options = options or {}
    batch_limit: Optional[int] = options.get("batch_limit")
    factor, max_factor = 1, 5
    init_kwargs = {}
    if "eta" in options:
        init_kwargs["eta"] = options.get("eta")
    if options.get("nonnegative") or is_nonnegative(acq_function):
        init_func = initialize_q_batch_nonneg
        if "alpha" in options:
            init_kwargs["alpha"] = options.get("alpha")
    else:
        init_func = initialize_q_batch
    if q is None:
        q = 1

    while factor < max_factor:
        with warnings.catch_warnings(record=True) as ws:
            # Generate random points on the manifold
            manifold_samples = [manifold.random_point() for i in range(raw_samples * factor * q)]
            if not isinstance(manifold, Product):
                points = [torch.from_numpy(point)[None, None] for point in manifold_samples]
            else:
                points = [torch.from_numpy(np.concatenate(point))[None, None] for point in manifold_samples]
            X_rnd = torch.cat(points).to(device)

            # If necessary post-process the points
            if post_processing_manifold is not None:
                X_rnd = post_processing_manifold(X_rnd)

            with torch.no_grad():
                if batch_limit is None:
                    batch_limit = X_rnd.shape[0]

                Y_rnd_list = []
                start_idx = 0
                while start_idx < X_rnd.shape[0]:
                    end_idx = min(start_idx + batch_limit, X_rnd.shape[0])
                    Y_rnd_curr = acq_function(X_rnd[start_idx:end_idx])
                    Y_rnd_list.append(Y_rnd_curr)
                    start_idx += batch_limit

                Y_rnd = torch.cat(Y_rnd_list).to(X_rnd)

            batch_initial_conditions = init_func(X=X_rnd, Y=Y_rnd, n=num_restarts, **init_kwargs)

            # Post-process the initial conditions if we have a product of manifolds
            if isinstance(manifold, Product):
                initial_conditions = []
                for i in range(batch_initial_conditions.shape[0]):
                    for j in range(batch_initial_conditions.shape[1]):
                        idx = (X_rnd == batch_initial_conditions[i, j]).nonzero(as_tuple=True)
                        # TODO if we use q!=1, we must check the following line.
                        initial_conditions.append(manifold_samples[idx[0][0] + raw_samples * idx[1][0]])
                batch_initial_conditions = initial_conditions
            # Otherwise, squeeze and transform to numpy array
            else:
                batch_initial_conditions = torch.squeeze(batch_initial_conditions).cpu().detach().numpy()

            if not any(issubclass(w.category, BadInitialCandidatesWarning) for w in ws):
                return batch_initial_conditions

            if factor < max_factor:
                factor += 1

    warnings.warn("Unable to find non-zero acquisition function values - initial conditions are being selected "
                  "randomly.", BadInitialCandidatesWarning)
    return batch_initial_conditions
