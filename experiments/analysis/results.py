"""Loading of the result files written by experiments/run.py."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LABELS = {
    "alpha_minus1_gabo": r"$\alpha_{-1}$-GaBO",
    "alpha0_gabo": r"$\alpha_0$-GaBO",
    "sphere_eucl_bo": r"$\mathbb{S}^d$-Eucl. BO",
    "boris": "BORIS",
    "alpha0_gabo_euclidean_kernel": "sphere, Eucl. kernel, Riem. opt.",
    "sphere_eucl_bo_riemannian_kernel": "sphere, Riem. kernel, Eucl. opt.",
    "alpha_minus1_gabo_euclidean_kernel": "simplex, Eucl. kernel, Riem. opt.",
    "boris_riemannian_kernel": "simplex, Riem. kernel, Eucl. opt.",
    "astral_alpha_minus1_gabo": r"astral $\alpha_{-1}$-GaBO",
    "astral_eucl_bo": "Eucl. BO (projected GD)",
}
COLORS = {
    "alpha_minus1_gabo": "#CC6677",
    "alpha0_gabo": "#DDCC77",
    "sphere_eucl_bo": "#332288",
    "boris": "#88CCEE",
    "astral_alpha_minus1_gabo": "#C021A5",
    "astral_eucl_bo": "#D9ED54",
}
ORDER = list(LABELS)
LOG_EPS = 1e-12


def load_experiment(root):
    """{problem: {method: [result dict, ...]}} for the experiment folder `root` (results/<experiment>)."""
    out = defaultdict(lambda: defaultdict(list))
    for path in sorted(Path(root).glob("*/*/seed_*.json")):
        problem, method = path.parts[-3], path.parts[-2]
        out[problem][method].append(json.loads(path.read_text()))
    return {p: dict(sorted(m.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else 99))
            for p, m in sorted(out.items())}


def histories(runs, log_regret=True):
    """
    Best-so-far histories (runs x iterations) in the scale used in the paper:
    log10(f_best - f*) for benchmarks, F = -objective for maximization problems, the objective otherwise.
    """
    n = min(len(r["best_f_hist"]) for r in runs)
    h = np.array([np.asarray(r["best_f_hist"][:n], dtype=float) for r in runs])
    first = runs[0]
    if "f_star" in first and log_regret:
        return np.log10(h - first["f_star"] + LOG_EPS), r"$\log_{10}(f - f^*)$"
    if first.get("maximize"):
        return -h, r"$F$ (maximized)"
    return h, "objective (minimized)"
