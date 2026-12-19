"""
Train the MLP oracle of the concrete experiment (App. D) on the UCI concrete compressive strength dataset
(OpenML "Concrete_Data").

The weights used in the paper are `concrete_oracle.pth` in this folder. The original training run was not seeded,
so retraining gives a different (but statistically similar) oracle; this script writes `concrete_oracle_retrained.pth`
and never overwrites the paper weights.

Inputs: the 8 features (7 component quantities and age) divided by their maximum over the dataset.
Split: 20% test, then 20% of the rest for validation. Adam (lr 1e-3, weight decay 1e-5), batch size 32,
MSE loss, ReduceLROnPlateau (factor 0.5, patience 15), early stopping with patience 30, at most 500 epochs.

Usage: python experiments/concrete/train_oracle.py [--seed 0]
"""

import argparse
import copy
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from problems.concrete import ConcreteNet  # noqa: E402


def load_data():
    import openml
    dataset = openml.datasets.get_dataset("Concrete_Data")
    df, _, _, _ = dataset.get_data()
    X = df[df.columns[:-1]].values.astype(np.float64)
    y = df[df.columns[-1]].values.astype(np.float64)
    return X / X.max(axis=0), y


def main(seed):
    torch.manual_seed(seed)
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, shuffle=True)

    def loader(a, b, shuffle):
        return DataLoader(TensorDataset(torch.FloatTensor(a), torch.FloatTensor(b)), batch_size=32, shuffle=shuffle)

    train_loader, val_loader = loader(X_train, y_train, True), loader(X_val, y_val, False)

    model = ConcreteNet(X.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)

    best_val, best_state, patience = float("inf"), None, 0
    for epoch in range(500):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb).squeeze(), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = np.mean([criterion(model(xb).squeeze(), yb).item() for xb, yb in val_loader])
        scheduler.step(val_loss)
        if val_loss < best_val:
            best_val, best_state, patience = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= 30:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(torch.FloatTensor(X_test)).squeeze().numpy()
    r2 = 1 - np.sum((y_test - pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
    out = os.path.join(os.path.dirname(__file__), "concrete_oracle_retrained.pth")
    torch.save(model.state_dict(), out)
    print(f"stopped at epoch {epoch + 1}, validation MSE {best_val:.2f}, test R2 {r2:.3f} -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args().seed)
