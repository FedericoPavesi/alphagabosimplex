"""
Run the experiments of the paper from a configuration file.

    python experiments/run.py experiments/configs/benchmarks.yaml
    python experiments/run.py experiments/configs/benchmarks.yaml --problems Ackley_d2 --methods alpha0_gabo --seeds 0-4

Each run is saved to <out>/<experiment>/<problem>/<method>/seed_XX.json; existing runs are skipped unless
--overwrite is given, so an interrupted experiment can be resumed by launching the same command again.
In the configuration, a method entry can name its method class with `method:` (e.g. the variants of the ablation).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

EXPERIMENTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENTS_DIR))

from alphagabo import make_method, run_bo  # noqa: E402
from alphagabo.utils import seed_value  # noqa: E402
from problems import build_problems  # noqa: E402

DTYPES = {"float32": torch.float32, "float64": torch.float64}


def parse_seeds(text):
    """'0-24' -> [0, ..., 24]; '0,3,7' -> [0, 3, 7]."""
    seeds = []
    for part in str(text).split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def to_json(obj):
    if isinstance(obj, dict):
        return {k: to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, (np.ndarray, torch.Tensor)):
        return to_json(obj.tolist())
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="YAML configuration file (see experiments/configs)")
    parser.add_argument("--methods", nargs="+", help="subset of the methods of the configuration")
    parser.add_argument("--problems", nargs="+", help="subset of the problems, by name (e.g. Ackley_d5)")
    parser.add_argument("--seeds", help="run indices, e.g. '0-24' or '0,3,7' (default: the configuration's)")
    parser.add_argument("--out", type=Path, default=Path("results"), help="output root (default: ./results)")
    parser.add_argument("--n-iter", type=int, help="override the number of BO iterations (e.g. for a quick test)")
    parser.add_argument("--overwrite", action="store_true", help="rerun existing runs")
    parser.add_argument("--quiet", action="store_true", help="no per-iteration output")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    experiment = config.get("name", args.config.stem)
    torch.set_default_dtype(DTYPES[config.get("dtype", "float64")])
    seeds = parse_seeds(args.seeds if args.seeds is not None else config.get("seeds", "0-24"))
    bo_options = config.get("bo", {})

    methods = config["methods"]
    if args.methods:
        unknown = set(args.methods) - set(methods)
        if unknown:
            parser.error(f"methods not in the configuration: {sorted(unknown)}")
        methods = {k: v for k, v in methods.items() if k in args.methods}

    problems = [p for spec in config["problems"] for p in build_problems(spec)]
    if args.problems:
        problems = [p for p in problems if p[0] in args.problems]
        if not problems:
            parser.error("no problem matches --problems")

    for problem_name, n_iter, factory in problems:
        n_iter = args.n_iter or n_iter
        for method_key, method_options in methods.items():
            for seed_id in seeds:
                path = args.out / experiment / problem_name / method_key / f"seed_{seed_id:02d}.json"
                if path.exists() and not args.overwrite:
                    print(f"[skip] {path}")
                    continue
                print(f"\n=== {experiment} | {problem_name} | {method_key} | seed {seed_id} ===")
                problem = factory(seed_value(seed_id))
                options = dict(method_options or {})
                method = make_method(options.pop("method", method_key), **options)
                start = time.time()
                try:
                    result = run_bo(problem, problem.domain, method, n_iter=n_iter, seed_id=seed_id,
                                    verbose=not args.quiet, **bo_options)
                finally:
                    problem.close()
                result.update(
                    experiment=experiment, problem=problem_name, maximize=problem.maximize,
                    method_options=method_options or {}, bo_options=bo_options, dtype=config.get("dtype", "float64"),
                    wall_time=time.time() - start, **problem.extra(result),
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(to_json(result)))
                status = "FAILED at iteration %s" % result["failed_iteration"] if result["failed"] else "done"
                best = result["best_f_hist"][-1]
                best_text = f"best F {-best:.6g}" if problem.maximize else f"best objective {best:.6g}"
                print(f"[{status}] {best_text} -> {path}")


if __name__ == "__main__":
    main()
