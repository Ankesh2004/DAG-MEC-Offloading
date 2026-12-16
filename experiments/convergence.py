"""
Hypervolume of the deadline-feasible front against the number of decoded profiles (centre scenario and 40 applications,
10 instances each). The fronts of all methods at all checkpoints of an instance are normalized together.

Usage: python -m experiments.convergence run | analyze
"""
import sys
import time

import numpy as np

from dagmec.baselines import OPTIMIZERS, make_optimizer
from dagmec.metrics import front_quality
from dagmec.problem import BUDGET, optimize
from experiments.optimizers import cases, make_problem
from experiments.runner import load, report, run
from experiments.scenarios import SEEDS_CONVERGENCE

NAMES = ("centre", "A40")
CHECKPOINTS = [int(k) for k in np.unique(np.round(np.logspace(np.log10(50), np.log10(BUDGET), 30)).astype(int))]


def work(job):
    problem = make_problem(job["scenario"], job["seed"])
    start = time.perf_counter()
    optimize(problem, make_optimizer(job["method"], problem, job["seed"]), job["seed"])
    return dict(wall=time.perf_counter() - start, fronts=[problem.front(k)[0].tolist() for k in CHECKPOINTS])


def curves(records, name):
    """{method: HV array (instances x checkpoints)}."""
    out = {m: [] for m in OPTIMIZERS}
    for d in cases(records)[name].values():
        q = front_quality({(m, i): F for m in OPTIMIZERS for i, F in enumerate(d[m]["fronts"])})
        for m in OPTIMIZERS:
            out[m].append([q[(m, i)][0] for i in range(len(CHECKPOINTS))])
    return {m: np.array(v) for m, v in out.items()}


def analyze():
    records, lines = load("convergence"), []
    for name in NAMES:
        median = {m: np.median(v, axis=0) for m, v in curves(records, name).items()}
        lines += [f"== {name}: median HV after k decoded profiles",
                  f"{'k':>6s}" + "".join(f"{m:>10s}" for m in OPTIMIZERS)]
        lines += [f"{k:6d}" + "".join(f"{median[m][i]:10.3f}" for m in OPTIMIZERS) for i, k in enumerate(CHECKPOINTS)]
        for m in OPTIMIZERS[1:]:
            reached = np.where(median["DSMA"] >= median[m][-1])[0]
            if median[m][-1] > 0 and len(reached):
                k = CHECKPOINTS[reached[0]]
                lines.append(f"DSMA reaches the final median HV of {m} ({median[m][-1]:.3f}) after {k} decodes "
                             f"({100 * k / BUDGET:.0f}% of the budget)")
        wall = {m: np.median([d[m]["wall"] for d in cases(records)[name].values()]) for m in OPTIMIZERS}
        lines += ["median run time (s): " + ", ".join(f"{m} {w:.0f}" for m, w in wall.items()), ""]
    report("convergence", lines)


def main(args):
    if args[0] == "analyze":
        return analyze()
    run("convergence", [dict(scenario=n, seed=sd, method=m) for n in reversed(NAMES) for sd in SEEDS_CONVERGENCE
                        for m in OPTIMIZERS], work)


if __name__ == "__main__":
    main(sys.argv[1:]) if len(sys.argv) > 1 else print(__doc__)
