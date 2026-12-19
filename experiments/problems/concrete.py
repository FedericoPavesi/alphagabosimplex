"""
Concrete compressive strength (Sec. 5.2, App. D).

Search space Delta^6 x [0, 1]: proportions of the 7 components of the mixture and age. The oracle is the MLP of
App. D trained on the UCI concrete dataset (see experiments/concrete/train_oracle.py); its inputs are the 8
features divided by their maximum over the dataset. The BO minimizes -strength; F = strength (MPa) is reported.
"""

import os

import numpy as np
import torch
import torch.nn as nn

from alphagabo import Interval, Simplex
from problems import Problem


class ConcreteNet(nn.Module):
    """MLP oracle of App. D (the network used for the paper; weights in experiments/concrete/concrete_oracle.pth)."""

    def __init__(self, input_dim=8):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.network(x)


class ConcreteProblem(Problem):
    name = "concrete"
    domain = [Simplex(7), Interval(0.0, 1.0)]
    maximize = True

    def __init__(self, oracle_path):
        if not os.path.isabs(oracle_path):
            oracle_path = os.path.join(os.path.dirname(__file__), "..", "..", oracle_path)
        self.oracle = ConcreteNet(8)
        try:
            self.oracle.load_state_dict(torch.load(oracle_path, map_location="cpu"))
        except (FileNotFoundError, RuntimeError) as err:
            raise RuntimeError(f"Cannot load the concrete oracle {oracle_path} (the weights of the paper are "
                               "experiments/concrete/concrete_oracle.pth)") from err
        self.oracle.eval()

    def __call__(self, z):
        x = torch.as_tensor(np.asarray(z), dtype=torch.get_default_dtype())
        self.oracle.to(x.dtype)
        with torch.no_grad():
            return -float(self.oracle(x[None])[0, 0])
