# α-GaBO: Bayesian optimization over the probability simplex

Code for the paper

> F. Pavesi, A. Candelieri, N. Jaquier. **Information Theoretic Bayesian Optimization over the Probability Simplex**. Proceedings of the 42nd Conference on Uncertainty in Artificial Intelligence (UAI 2026), PMLR 337:5356–5373, 2026. [PMLR](https://proceedings.mlr.press/v337/pavesi26a.html)

α-GaBO optimizes expensive black-box functions whose inputs are probability vectors (weights, mixtures, proportions). It endows the simplex with the α-geometries of information geometry and runs geometry-aware Bayesian optimization (GaBO) on it: a Riemannian kernel for the Gaussian process and Riemannian optimization of the acquisition function.

This repository is an **extension of [MaternGaBO](https://github.com/NoemieJaquier/MaternGaBO) / [GaBOtorch](https://github.com/NoemieJaquier/GaBOtorch)** by Noémie Jaquier. The parts of `BoManifolds` that α-GaBO uses are included in [`src/alphagabo/gabo`](src/alphagabo/gabo), with the upstream file layout, ported to the released `pymanopt 2.2.1` (no patched packages). [`NOTICE.md`](src/alphagabo/gabo/NOTICE.md) lists the origin of every file and each change.

## Contents

1. [Installation](#installation)
2. [Quickstart](#quickstart)
3. [Methods](#methods)
4. [Repository structure](#repository-structure)
5. [Reproducing the experiments](#reproducing-the-experiments)
6. [Astral extension](#astral-extension)
7. [Tests](#tests)
8. [Citation](#citation)
9. [License](#license)

## Installation

Python 3.10–3.13 (3.12 recommended). Python 3.14 is not supported: `linear-operator 0.6` (required by `gpytorch 1.14` and `botorch 0.7.0`) uses `torch.jit.script`, which is not available there. If your system Python is 3.14, [uv](https://docs.astral.sh/uv/) can create the environment with Python 3.12.

```bash
git clone https://github.com/FedericoPavesi/alphagabosimplex.git
cd alphagabosimplex
uv venv --python 3.12 --seed .venv        # or: python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt # versions used for the paper
python -m pip install -e ".[test]"
```

| File | Use |
|---|---|
| `requirements.txt` | versions used for the paper (Python 3.12, `torch 2.8.0`, MuJoCo 3.4.0) |
| `pyproject.toml` | installable package; pins `botorch 0.7.0`, `gpytorch 1.14`, `linear-operator 0.6`, `pymanopt 2.2.1`; extras `experiments`, `robotics`, `test` |

| Environment variable | Effect |
|---|---|
| `ALPHAGABO_DEVICE` | `cpu` or `cuda` (default: CUDA if available) |

## Quickstart

```python
import numpy as np
import torch
from alphagabo import Simplex, Interval, make_method, run_bo

torch.set_default_dtype(torch.float64)

def objective(z):                      # z: numpy array, a point of the domain
    return float(np.sum((z - [0.6, 0.3, 0.1, 0.0]) ** 2))

result = run_bo(objective, domain=[Simplex(4)], method=make_method("alpha_minus1_gabo"), n_iter=30)
print(result["best_f_hist"][-1], result["best_z"])
```

| Element | Description |
|---|---|
| `domain` | list of blocks: `Simplex(n)` (n weights summing to one, i.e. Δ^{n-1}) and `Interval(low, high)`; several blocks give a product space, e.g. `[Simplex(7), Interval(0, 1)]` or `[Simplex(4)] * 10` |
| `make_method(key, **options)` | `key` from the table below; options: `kernel` (`"gaussian"` or `"matern"`), `nu`, `num_restarts`, `raw_samples`, `solver_options`, `kernel_geometry` (`"riemannian"` or `"euclidean"`, kernel swap of the ablation of App. B); `orthant_constraints` (`alpha0_gabo`); `project_candidates` (Euclidean methods, robotics runs) |
| `run_bo(objective, domain, method, n_iter, n_init=5, seed_id=0, acquisition="ExpectedImprovement", ucb_beta=2.0)` | minimizes `objective`; `acquisition` is `"ExpectedImprovement"` or `"UpperConfidenceBound"` |
| result | dictionary: `z_eval`, `y_eval` (evaluated points and values), `best_f_hist`, `best_z`, `lengthscales`, `outputscales`, `iteration_times`, `failed` |

A runnable version is in [`examples/quickstart.py`](examples/quickstart.py).

## Methods

| Key | Name in the paper | Search space | GP kernel | Acquisition optimizer |
|---|---|---|---|---|
| `alpha_minus1_gabo` | α₋₁-GaBO | simplex with the exponential connection (α = −1) | Riemannian SE / Matérn on the sphere, via √x | Riemannian trust regions |
| `alpha0_gabo` | α₀-GaBO | positive orthant of the sphere, s = √x (Levi-Civita connection, α = 0) | Riemannian SE / Matérn on the sphere | constrained Riemannian trust regions (0 ≤ sᵢ ≤ 1) |
| `sphere_eucl_bo` | S^d-Eucl. BO | s = √x | Euclidean SE / Matérn | SLSQP with ‖s‖ = 1 |
| `boris` | BORIS | x | Euclidean SE / Matérn | SLSQP with Σxᵢ = 1 |
| `astral_alpha_minus1_gabo` | astral α₋₁-GaBO | astral simplex (simplex and its faces) | Riemannian SE / Matérn | Riemannian gradient descent |
| `astral_eucl_bo` | Eucl. BO (projected GD) | x | Euclidean SE / Matérn | projected gradient descent |

`Interval` blocks are handled with a Euclidean SE kernel and box constraints in all methods.

## Repository structure

```
src/alphagabo/
├── gabo/            vendored MaternGaBO code (kernels on the sphere, trust regions, SLSQP)
├── manifolds.py     PositiveOrthantSphere, SimplexAlphaGeometry, sphere map, projection onto the simplex
├── kernels.py       sphere kernels expressed in simplex coordinates
├── methods.py       the BO methods of the table above
├── bo.py            BO loop (run_bo)
├── benchmarks.py    Ackley, Rosenbrock, Griewank on the simplex
├── astral/          astral simplex, Riemannian / projected gradient descent
└── utils.py         device and seeding
experiments/
├── run.py           runs an experiment from a configuration file
├── configs/         one YAML file per experiment of the paper
├── problems/        objective functions (benchmarks, concrete, Olympus, classifiers, robotics)
├── analysis/        plots and LaTeX tables
├── concrete/        concrete oracle network and its training script
├── olympus_env/     evaluator for the separate Olympus environment
└── robotics/        download script for the RB-Y1 model
examples/            quickstart
tests/               unit and smoke tests
```

## Reproducing the experiments

All commands are run from the repository root.

```bash
python experiments/run.py experiments/configs/<experiment>.yaml          # all problems, methods and seeds
python experiments/analysis/plot.py results/<experiment>                  # convergence plots + boxplots
python experiments/analysis/tables.py results/<experiment>                # median / IQR / Mann-Whitney tables
python experiments/analysis/tables.py results/ablation --log              # Table 3 (log10 regret)
python experiments/analysis/tables.py results/benchmarks --times Ackley_d2 Ackley_d5 Ackley_d10   # Table 4
```

| Paper | Config | Search space | Iterations × seeds | Extra requirements |
|---|---|---|---|---|
| Sec. 5.1, benchmarks | `benchmarks.yaml` | Δ², Δ⁵, Δ¹⁰ | 100 (300 for Δ¹⁰) × 25 | – |
| Sec. 5.2, concrete design | `concrete.yaml` | Δ⁶ × [0, 1] | 100 × 25 | – (oracle included) |
| Sec. 5.2, Olympus photovoltaics | `olympus.yaml` | Δ³ | 100 × 25 | Olympus environment |
| Sec. 5.3, classifier mixtures | `classifiers.yaml` | Δ⁷ | 100 × 25 | internet access (OpenML) |
| Sec. 5.4, robotics | `robotics.yaml` | (Δ³)¹⁰ | 100 × 26 | MuJoCo, RB-Y1 model |
| App. B, ablation | `ablation.yaml` | Δ⁵ (Griewank) | 100 × 25 | – |
| App. C, runtimes | `benchmarks.yaml` (Ackley) | Δ², Δ⁵, Δ¹⁰ | – | – |
| Optimum on the border of the simplex | `border.yaml` | Δ⁵ (Ackley, optimum on a face) | 100 × 25 | – |
| Astral extension | `astral.yaml` | Δ², Δ⁵, Δ¹⁰ (optimum on a face) | 100 × 25 | – |

### Options of `run.py`

| Option | Effect |
|---|---|
| `--problems Ackley_d5 ...` | subset of problems (names as in the result folders) |
| `--methods alpha0_gabo ...` | subset of methods |
| `--seeds 0-4` or `--seeds 0,3,7` | subset of runs |
| `--n-iter 3` | fewer iterations, for a quick test |
| `--out DIR` | output root (default `results/`) |
| `--overwrite` | rerun existing runs (otherwise they are skipped, so an interrupted experiment resumes) |

### Results

| Item | Value |
|---|---|
| File | `results/<experiment>/<problem>/<method>/seed_XX.json` |
| Content | evaluated points, values, best-so-far history, GP hyperparameters, time of the acquisition optimization at each iteration, configuration |
| Seeds | run `seed_id` uses seed `np.random.RandomState(1234).randint(0, 2**16, 100)[seed_id]` for `random`, `numpy` and `torch` |
| Precision | `float32` for benchmarks, Olympus and astral; `float64` for concrete, classifiers and robotics (`dtype` in the config) |
| Sign | all problems are minimized; concrete is a maximization problem, so its plots and tables report F = −objective |

### Concrete

| Item | Value |
|---|---|
| Oracle | `experiments/concrete/concrete_oracle.pth`, the network used for the paper |
| Retraining | `python experiments/concrete/train_oracle.py` (writes `concrete_oracle_retrained.pth`; needs OpenML) |

### Olympus

Olympus needs Python 3.8 and TensorFlow 2.13, so it runs in a separate environment; `run.py` starts `experiments/olympus_env/evaluator.py` in that environment and exchanges points and values through files.

```bash
python3.8 -m venv experiments/olympus_env/.venv
experiments/olympus_env/.venv/bin/pip install -r experiments/olympus_env/requirements.txt
python experiments/run.py experiments/configs/olympus.yaml
```

| Environment variable | Effect |
|---|---|
| `OLYMPUS_PYTHON` | Python interpreter of the Olympus environment (default `experiments/olympus_env/.venv/bin/python`) |

### Robotics

```bash
bash experiments/robotics/get_rby1_model.sh       # RB-Y1 model from rby1-sdk, pinned commit (MuJoCo is in requirements.txt)
python experiments/run.py experiments/configs/robotics.yaml
```

| Item | Value |
|---|---|
| Model | `experiments/robotics/rby1-sdk/models/rby1a/mujoco/model.xml`, or set `RBY1_MODEL_PATH` |
| Simulation parameters | in `robotics.yaml`; these are the values used to produce the results of the paper |
| Cost | about 15 s of CPU per evaluation |
| Reproducibility | rollouts are deterministic on a given machine; across machines or MuJoCo builds the loss can differ slightly, because contact dynamics amplify rounding differences |

## Astral extension

The astral simplex adds the faces of the simplex to the domain, so that optima with zero components can be reached. `astral_alpha_minus1_gabo` follows the exponential geodesics, which collapse onto a face in finite time, with Riemannian gradient descent; `astral_eucl_bo` is the Euclidean baseline with projected gradient descent. `astral.yaml` places the optimum at the barycenter of the face spanned by the first ⌊n/2⌋ vertices (`base: face`).

## Tests

```bash
ALPHAGABO_DEVICE=cpu python -m pytest -q
```

| File | Checks |
|---|---|
| `test_manifolds.py` | seed protocol, initial design, sphere map, exponential / logarithmic maps, Riemannian gradient, projection onto the simplex |
| `test_kernels.py` | simplex kernels equal the sphere kernels at √x; positive semi-definite and normalized |
| `test_benchmarks.py` | benchmark minima at the base point, also on a face of the simplex |
| `test_methods.py` | every method on simplex, simplex × interval and product-of-simplices domains |
| `test_bo_smoke.py` | two BO iterations per method |

## Citation

```bibtex
@InProceedings{pmlr-v337-pavesi26a,
  title     = {Information Theoretic {B}ayesian Optimization over the Probability Simplex},
  author    = {Pavesi, Federico and Candelieri, Antonio and Jaquier, No{\'e}mie},
  booktitle = {Proceedings of the 42nd Conference on Uncertainty in Artificial Intelligence},
  pages     = {5356--5373},
  year      = {2026},
  editor    = {Perkovi{\'c}, Emilija and Malinsky, Daniel},
  volume    = {337},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v337/pavesi26a.html}
}
```

Please also cite the GaBO papers on which this code builds:

```bibtex
@inproceedings{jaquier2020gabo,
  title     = {Bayesian Optimization Meets {R}iemannian Manifolds in Robot Learning},
  author    = {Jaquier, No{\'e}mie and Rozo, Leonel and Calinon, Sylvain and B{\"u}rger, Mathias},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2020},
  url       = {https://proceedings.mlr.press/v100/jaquier20a.html}
}

@inproceedings{jaquier2022maternGaBO,
  title     = {Geometry-aware {B}ayesian Optimization in Robotics using {R}iemannian {M}at{\'e}rn Kernels},
  author    = {Jaquier, No{\'e}mie and Borovitskiy, Viacheslav and Smolensky, Andrei and Terenin, Alexander and Asfour, Tamim and Rozo, Leonel},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2022},
  url       = {https://proceedings.mlr.press/v164/jaquier22a.html}
}
```

## License

MIT, see [LICENSE](LICENSE). The code in `src/alphagabo/gabo` comes from MaternGaBO / GaBOtorch (MIT, © Noémie Jaquier). The RB-Y1 model is not included; it is downloaded from [rby1-sdk](https://github.com/RainbowRobotics/rby1-sdk) (Apache 2.0).
