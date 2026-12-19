"""Bayesian optimization loop shared by all methods."""

import time
import traceback
from typing import Callable, Sequence

import numpy as np
import torch
import gpytorch
import botorch
from botorch.acquisition import ExpectedImprovement, UpperConfidenceBound

from alphagabo.methods import Block, Method, flatten_point
from alphagabo.utils import get_device, seed_everything


def _gp_collapse_flag(model, manifold, n_test=20):
    """
    Diagnostic: 1 if the GP posterior is constant on random points of the search space, 2 if it is constant up to
    1e-4, 0 otherwise.
    """
    x_test = torch.tensor(np.array([flatten_point(manifold.random_point()) for _ in range(n_test)])).to(get_device())
    out = model(x_test)
    loc, cov = out.loc, out.covariance_matrix.squeeze()
    if (loc == loc[0]).sum() == n_test and (cov == cov[0]).sum() == n_test:
        return 1
    if (loc.round(decimals=4) == loc[0].round(decimals=4)).sum() == n_test \
            and (cov.round(decimals=4) == cov[0].round(decimals=4)).sum() == n_test:
        return 2
    return 0


def _lengthscales(model):
    base = model.covar_module.base_kernel
    kernels = base.kernels if isinstance(base, gpytorch.kernels.ProductKernel) else [base]
    return [k.lengthscale.detach().cpu().numpy().ravel().tolist() for k in kernels]


def run_bo(
    objective: Callable[[np.ndarray], float],
    domain: Sequence[Block],
    method: Method,
    n_iter: int,
    n_init: int = 5,
    seed_id: int = 0,
    acquisition: str = "ExpectedImprovement",
    ucb_beta: float = 2.0,
    verbose: bool = True,
) -> dict:
    """
    Minimize `objective` over `domain` with `method`.

    :param objective: function of a point of the domain (1-D numpy array of domain coordinates) returning a float;
        the BO minimizes it
    :param domain: list of `Simplex` / `Interval` blocks
    :param method: a `alphagabo.methods.Method`
    :param n_iter: number of BO iterations after the initial design
    :param n_init: number of random initial points
    :param seed_id: run index (0 <= seed_id < 100), see `alphagabo.utils.seed_everything`
    :param acquisition: "ExpectedImprovement" or "UpperConfidenceBound"
    :param ucb_beta: beta of the upper (here lower) confidence bound
    :param verbose: print one line per iteration
    :return: dictionary with the evaluated points (search and domain coordinates), values, best-so-far history and
        GP diagnostics. If an exception occurs, the run stops, `failed` is True and the histories are padded with the
        last best value.
    """
    device = get_device()
    seed = seed_everything(seed_id)

    def evaluate(x_search: torch.Tensor) -> torch.Tensor:
        z = method.to_domain(x_search, domain).detach().cpu().numpy()
        return torch.tensor([float(objective(z))], dtype=torch.float64)

    manifold = method.manifold(domain)

    # Initial design: uniform random points of the search space
    x_data = torch.tensor(np.array([flatten_point(manifold.random_point()) for _ in range(n_init)])).to(device)
    y_data = torch.zeros(n_init, dtype=torch.float64)
    for n in range(n_init):
        y_data[n] = evaluate(x_data[n])[0]
    y_data = y_data.to(device)

    # GP model
    k_fct = gpytorch.kernels.ScaleKernel(method.kernel(domain),
                                         outputscale_prior=gpytorch.priors.GammaPrior(2.0, 0.15)).to(device)
    noise_prior = gpytorch.priors.GammaPrior(1.1, 0.05)
    noise_prior_mode = (noise_prior.concentration - 1) / noise_prior.rate
    lik_fct = gpytorch.likelihoods.GaussianLikelihood(noise_prior=noise_prior,
                                                      noise_constraint=gpytorch.constraints.GreaterThan(1e-8),
                                                      initial_value=noise_prior_mode).to(device)
    model = botorch.models.SingleTaskGP(x_data, y_data[:, None], covar_module=k_fct, likelihood=lik_fct).to(device)
    mll_fct = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model).to(device)

    best_f = [y_data.min(0)[0]]
    record = {"lengthscales": [], "outputscales": [], "gp_collapse": [], "iteration_times": []}
    failed, error_message, failed_iteration = False, None, None

    iteration = -1
    try:
        for iteration in range(n_iter):
            botorch.fit_gpytorch_model(mll=mll_fct)
            record["lengthscales"].append(_lengthscales(model))
            record["outputscales"].append(float(model.covar_module.outputscale.detach().cpu()))
            record["gp_collapse"].append(_gp_collapse_flag(model, manifold))

            if acquisition == "ExpectedImprovement":
                acq_fct = ExpectedImprovement(model=model, best_f=best_f[-1], maximize=False)
            elif acquisition == "UpperConfidenceBound":
                acq_fct = UpperConfidenceBound(model=model, beta=ucb_beta, maximize=False)
            else:
                raise ValueError(f"Unknown acquisition {acquisition!r}")
            acq_fct.to(device)

            start = time.time()  # time of the acquisition optimization, as in the runs of the paper (App. C)
            new_x = method.optimize_acquisition(acq_fct, domain, manifold).to(device)
            record["iteration_times"].append(time.time() - start)

            new_y = evaluate(new_x[0]).to(device)
            x_data = torch.cat((x_data, new_x))
            y_data = torch.cat((y_data, new_y))
            best_f.append(y_data.min(0)[0])
            model.set_train_data(x_data, y_data, strict=False)

            if verbose:
                print(f"[{method.key} | seed {seed_id}] iter {iteration + 1}/{n_iter}  "
                      f"f = {new_y.item():.6g}  best = {best_f[-1].item():.6g}", flush=True)

    except KeyboardInterrupt:
        raise
    except Exception as err:
        failed, failed_iteration = True, iteration
        error_message = f"{err}\n{traceback.format_exc()}"
        if verbose:
            print(f"[{method.key} | seed {seed_id}] failed at iteration {iteration}: {err}", flush=True)

    x_eval = x_data.detach().cpu().numpy()
    z_eval = method.to_domain(x_data, domain).detach().cpu().numpy()
    y_eval = y_data.detach().cpu().numpy()
    best_f_hist = np.minimum.accumulate(y_eval)
    n_total = n_init + n_iter
    if len(best_f_hist) < n_total:  # failed run: pad with the last best value
        best_f_hist = np.concatenate([best_f_hist, np.full(n_total - len(best_f_hist), best_f_hist[-1])])

    return {
        "method": method.key,
        "seed_id": seed_id,
        "seed": seed,
        "n_init": n_init,
        "n_iter": n_iter,
        "x_eval": x_eval.tolist(),
        "z_eval": z_eval.tolist(),
        "y_eval": y_eval.tolist(),
        "best_f_hist": best_f_hist.tolist(),
        "best_z": z_eval[int(np.argmin(y_eval))].tolist(),
        "failed": failed,
        "failed_iteration": failed_iteration,
        "error_message": error_message,
        **record,
    }
