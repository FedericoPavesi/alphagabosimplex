"""
Tables of the paper: median and interquartile range (IQR) of the final values, two-sided Mann-Whitney U test of
each method against the method with the best median (ties broken by the IQR); * p<0.05, ** p<0.01, *** p<0.001.
Best median/IQR in bold, second best in italics. Optionally, the table of the time per BO iteration.

    python experiments/analysis/tables.py results/benchmarks
    python experiments/analysis/tables.py results/benchmarks --times Ackley_d2 Ackley_d5 Ackley_d10
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from results import LABELS, histories, load_experiment


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def ranked(values, larger_is_better=False):
    """(set of best, set of second best) keys of a {key: value} dict."""
    sign = -1 if larger_is_better else 1
    levels = sorted({sign * v for v in values.values()})
    best = {k for k, v in values.items() if sign * v == levels[0]}
    second = {k for k, v in values.items() if len(levels) > 1 and sign * v == levels[1]}
    return best, second


def fmt(value, key, best, second):
    s = f"{value:.3f}"
    return rf"\textbf{{{s}}}" if key in best else rf"\textit{{{s}}}" if key in second else s


def problem_table(problem, methods, log_regret):
    finals, medians, iqrs = {}, {}, {}
    for method, runs in methods.items():
        h, scale = histories(runs, log_regret)
        finals[method] = h[:, -1]
        medians[method] = np.median(h[:, -1])
        q1, q3 = np.percentile(h[:, -1], [25, 75])
        iqrs[method] = q3 - q1
    maximize = next(iter(methods.values()))[0].get("maximize", False)
    best_med, second_med = ranked(medians, larger_is_better=maximize)
    best_iqr, second_iqr = ranked(iqrs)
    reference = min(best_med, key=lambda m: (iqrs[m], m))
    lines = [
        rf"% {problem} ({scale}); requires booktabs",
        r"\begin{table}[H]", r"\centering", r"\footnotesize",
        rf"\caption{{{problem.replace('_', ' ')}}}",
        r"\begin{tabular}{lccc}", r"\toprule",
        r"Method & Median & IQR & vs best ($p$-value) \\", r"\midrule",
    ]
    for method in methods:
        if method == reference:
            p_str = "--"
        else:
            _, p = mannwhitneyu(finals[method], finals[reference], alternative="two-sided")
            p_str = f"{p:.1e}{stars(p)}"
        lines.append(f"{LABELS.get(method, method)} & {fmt(medians[method], method, best_med, second_med)} & "
                     rf"{fmt(iqrs[method], method, best_iqr, second_iqr)} & {p_str} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def times_table(experiment, problems=None):
    """
    Table 4: median (IQR) of the time per BO iteration in seconds (time of the acquisition optimization, as stored in
    `iteration_times`), pooled over the runs, one column per problem.
    """
    problems = problems or list(experiment)
    methods = []
    for p in problems:
        methods += [m for m in experiment[p] if m not in methods]
    lines = [r"\begin{tabular}{l" + "c" * len(problems) + "}", r"\toprule",
             "Method & " + " & ".join(p.replace("_", " ") for p in problems) + r" \\", r"\midrule"]
    for method in methods:
        cells = []
        for p in problems:
            times = [t for r in experiment[p].get(method, []) for t in r.get("iteration_times", [])]
            if not times:
                cells.append("--")
                continue
            q1, med, q3 = np.percentile(times, [25, 50, 75])
            cells.append(f"{med:.3f} ({q3 - q1:.3f})")
        lines.append(f"{LABELS.get(method, method)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_dir", type=Path, help="results/<experiment>")
    parser.add_argument("--log", action="store_true", help="benchmarks: report log10(f - f*) (default: best values f, as in Table 1)")
    parser.add_argument("--times", nargs="*", metavar="PROBLEM",
                        help="also write the iteration-time table (Table 4), for the given problems (default: all), "
                             "e.g. --times Ackley_d2 Ackley_d5 Ackley_d10")
    parser.add_argument("--out", type=Path, help="output .tex file (default: <experiment_dir>/tables.tex)")
    args = parser.parse_args()
    experiment = load_experiment(args.experiment_dir)
    parts = [problem_table(p, m, args.log) for p, m in experiment.items()]
    if args.times is not None:
        parts.append("% time per BO iteration (s)\n" + times_table(experiment, args.times or None))
    text = "\n".join(parts)
    out = args.out or args.experiment_dir / "tables.tex"
    out.write_text(text)
    print(text)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
