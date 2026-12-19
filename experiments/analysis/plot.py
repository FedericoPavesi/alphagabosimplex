"""
Convergence plots: median best-so-far value with interquartile band, and boxplot of the final values.

    python experiments/analysis/plot.py results/benchmarks
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from results import COLORS, LABELS, histories, load_experiment  # noqa: E402


def plot_problem(problem, methods, out_dir, log_regret=True):
    fig, (ax, ax_box) = plt.subplots(1, 2, figsize=(8, 3.6), gridspec_kw={"width_ratios": [5, 1.4]}, sharey=True)
    finals, colors, labels = [], [], []
    for method, runs in methods.items():
        h, ylabel = histories(runs, log_regret)
        x = np.arange(h.shape[1])
        q25, med, q75 = np.percentile(h, [25, 50, 75], axis=0)
        color = COLORS.get(method)
        ax.plot(x, med, color=color, lw=2, label=f"{LABELS.get(method, method)} ({len(runs)})")
        ax.fill_between(x, q25, q75, color=color, alpha=0.25)
        finals.append(h[:, -1])
        colors.append(color)
        labels.append(LABELS.get(method, method))
    n_init = next(iter(methods.values()))[0]["n_init"]
    ax.axvline(n_init - 1, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("function evaluations")
    ax.set_ylabel(ylabel)
    ax.set_title(problem)
    ax.legend(fontsize=8)
    bp = ax_box.boxplot(finals, patch_artist=True, showfliers=False, widths=0.6)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
    for median in bp["medians"]:
        median.set_color("black")
    ax_box.set_xticks(range(1, len(labels) + 1), labels, rotation=60, ha="right", fontsize=7)
    ax_box.set_title("final")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{problem}.{ext}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_dir", type=Path, help="results/<experiment>")
    parser.add_argument("--out", type=Path, help="output folder (default: <experiment_dir>/plots)")
    parser.add_argument("--no-log", action="store_true", help="plot f instead of log10(f - f*) for benchmarks")
    args = parser.parse_args()
    out_dir = args.out or args.experiment_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    for problem, methods in load_experiment(args.experiment_dir).items():
        plot_problem(problem, methods, out_dir, log_regret=not args.no_log)
        print(f"saved {out_dir / problem}.pdf")


if __name__ == "__main__":
    main()
