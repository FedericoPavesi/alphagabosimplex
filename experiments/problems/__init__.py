"""
Optimization problems of the paper. Every problem exposes

    name      : identifier used for the result folder
    domain    : list of `alphagabo.Simplex` / `alphagabo.Interval` blocks
    maximize  : True if the reported quantity is F = -objective (the BO always minimizes the objective)
    __call__  : objective(z) -> float, z a point of the domain (numpy array)
    extra(result) -> dict : optional problem-specific information added to the result file
    close()   : release external resources (e.g. the Olympus process)

`build_problems(spec)` turns one entry of the `problems` list of a configuration file into
(name, n_iter, factory) triples, where `factory(seed)` builds the problem for a run.
"""

import numpy as np

from alphagabo import Simplex, make_benchmark


class Problem:
    name = None
    domain = None
    maximize = False

    def __call__(self, z):
        raise NotImplementedError

    def extra(self, result):
        return {}

    def close(self):
        pass


class BenchmarkProblem(Problem):
    """Benchmark function on Delta^d (Sec. 5.1). `base` = "barycenter" (paper) or "face" (astral experiment)."""

    def __init__(self, function, dim, base="barycenter", x_rescaling=None):
        n = dim + 1
        if base == "barycenter":
            base_point = np.full(n, 1.0 / n)
        elif base == "face":  # optimum at the barycenter of the face spanned by the first n // 2 vertices
            base_point = np.zeros(n)
            base_point[: n // 2] = 1.0 / (n // 2)
        else:
            raise ValueError(f"Unknown base {base!r}")
        self.f = make_benchmark(function, n, base=base_point, x_rescaling=x_rescaling)
        self.domain = [Simplex(n)]
        self.name = f"{function}_d{dim}" + ("_face" if base == "face" else "")

    def __call__(self, z):
        return float(self.f(z)[0])

    def extra(self, result):
        return {"f_star": self.f.optimum[1]}


def build_problems(spec):
    kind = spec["type"]
    if kind == "benchmark":
        out = []
        for dim in spec["dims"]:
            n_iter = spec.get("n_iter_by_dim", {}).get(dim, spec["n_iter"])
            factory = (lambda seed, d=dim: BenchmarkProblem(spec["function"], d, spec.get("base", "barycenter"),
                                                            spec.get("x_rescaling")))
            out.append((factory(0).name, n_iter, factory))
        return out
    if kind == "concrete":
        from problems.concrete import ConcreteProblem
        return [("concrete", spec["n_iter"], lambda seed: ConcreteProblem(spec["oracle"]))]
    if kind == "olympus":
        from problems.olympus import OlympusProblem
        opts = {k: v for k, v in spec.items() if k not in ("type", "n_iter")}
        return [(f"olympus_{spec['dataset']}", spec["n_iter"], lambda seed: OlympusProblem(**opts))]
    if kind == "classifiers":
        from problems.classifiers import ClassifierMixtureProblem
        return [(f"classifiers_{spec['dataset']}", spec["n_iter"],
                 lambda seed: ClassifierMixtureProblem(spec["dataset"], seed, spec.get("split_ratio", (0.6, 0.2, 0.2))))]
    if kind == "robotics":
        from problems.robotics import RoboticsProblem
        opts = {k: v for k, v in spec.items() if k not in ("type", "n_iter")}
        return [("robotics", spec["n_iter"], lambda seed: RoboticsProblem(**opts))]
    raise ValueError(f"Unknown problem type {kind!r}")
