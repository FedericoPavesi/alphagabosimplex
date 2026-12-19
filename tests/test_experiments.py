"""Configurations and problems of the experiments (no BO run)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from alphagabo import make_method  # noqa: E402
from problems import build_problems  # noqa: E402
from problems.concrete import ConcreteProblem  # noqa: E402


@pytest.mark.parametrize("config", sorted((ROOT / "experiments" / "configs").glob("*.yaml")), ids=lambda p: p.stem)
def test_configs(config):
    spec = yaml.safe_load(config.read_text())
    for key, options in spec["methods"].items():
        options = dict(options or {})
        make_method(options.pop("method", key), **options)
    for problem in spec["problems"]:
        assert build_problems(problem)


def test_concrete_oracle():
    """The oracle of the paper loads and gives a finite strength."""
    problem = ConcreteProblem("experiments/concrete/concrete_oracle.pth")
    z = np.concatenate([np.full(7, 1 / 7), [0.5]])
    assert np.isfinite(problem(z))


def test_robotics_weights():
    """Task weights (38) stay on the simplex, and are constant after the last RBF center."""
    from problems.robotics import TaskWeights
    pi = np.random.default_rng(0).dirichlet(np.ones(4), size=10)
    weights = TaskWeights(np.linspace(0, 30.0, 10), [2.0] * 10, pi)
    for t in (0.0, 7.3, 29.9):
        alpha = weights.value(t)
        assert np.all(alpha >= 0) and abs(alpha.sum() - 1) < 1e-12
    assert np.array_equal(weights.value(30.0), pi[-1])
