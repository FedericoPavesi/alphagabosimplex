"""Simplex with the alpha = -1 connection extended to the astral boundary."""

import numpy as np
import torch
from scipy.special import logsumexp

from alphagabo.manifolds import SimplexAlphaGeometry


class AstralSimplexAlphaGeometry(SimplexAlphaGeometry):
    """
    `SimplexAlphaGeometry` (alpha = -1) whose exponential and logarithmic maps accept infinite scores.

    Exponential map (dynamic support): for x_i > 0 the coordinate evolves multiplicatively, x_i exp(u_i); for x_i = 0
    the coordinate stays at zero unless u_i = +inf, in which case the iterate collapses onto the face spanned by the
    coordinates with u_i = +inf. Logarithmic map: if y has zeros where x does not, the score is +inf on the support of
    y and 0 elsewhere (projective centering instead of the arithmetic mean).
    """

    def __init__(self, n: int, alpha: float = -1.0):
        if alpha != -1:
            raise ValueError("The astral extension is defined for alpha = -1.")
        super().__init__(n, alpha)
        self.name = f"Astral simplex({n}) with alpha={alpha}"

    def inner_product(self, X, U, V):
        if isinstance(X, torch.Tensor):
            return self.metric_scale * torch.sum(X * U * V, dim=-1)
        return self.metric_scale * np.sum(X * U * V, axis=-1)

    def norm(self, X, U):
        if isinstance(X, torch.Tensor):
            return torch.sqrt(self.inner_product(X, U, U))
        return np.sqrt(self.inner_product(X, U, U))

    @staticmethod
    def exp_exponential(X, U):
        X = np.asarray(X, dtype=float)
        U = np.asarray(U, dtype=float)
        n = len(X)
        alive = X > 0

        log_num = np.full(n, -np.inf)
        log_num[alive] = np.log(X[alive]) + U[alive]
        # Dead coordinates stay dead for finite or -inf scores and are resurrected by +inf scores
        log_num[~alive & np.isposinf(U)] = np.inf

        # Any +inf dominates: collapse onto the corresponding face
        posinf = np.isposinf(log_num)
        if np.any(posinf):
            Y = np.zeros_like(X)
            Y[posinf] = 1.0 / np.sum(posinf)
            return Y

        finite = np.isfinite(log_num)
        if np.any(finite):
            Y = np.zeros_like(X)
            Y[finite] = np.exp(log_num[finite] - logsumexp(log_num[finite]))
            return Y

        # Complete collapse
        return np.ones_like(X) / n

    @staticmethod
    def log_exponential(X, Y):
        lib = torch if isinstance(X, torch.Tensor) else np
        r = lib.log(Y / X)
        neginf_mask = lib.isneginf(r)
        if lib.any(neginf_mask):
            out = lib.empty_like(r)
            out[neginf_mask] = 0.0
            out[~neginf_mask] = np.inf
            return out
        if lib is torch:
            return r - torch.sum(X * r, dim=-1, keepdim=True)
        return r - np.sum(X * r, axis=-1, keepdims=True)
