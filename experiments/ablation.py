"""
Ablation of DSMA and of the rank inside hybod: each variant differs from the full method in one point. Centre scenario
and two sub-channels, 20 instances each; the fronts of all variants of an instance are normalized together.

Usage: python -m experiments.ablation run | analyze
"""
import sys
import time

import numpy as np

from dagmec.dsma import DSMA
from dagmec.metrics import front_quality, holm, wilcoxon
from dagmec.problem import optimize
from dagmec.scheduling import rank_heft, rank_local
from experiments.optimizers import make_problem
from experiments.runner import load, report, run
from experiments.scenarios import SCENARIOS, SEEDS_ABLATION, instance

NAMES = ("centre", "N2")
VARIANTS = {                                    # switches of DSMA
    "full": {},
    "no seeding": dict(seeding=False),
    "no pre-screening": dict(prescreening=False),
    "no local search": dict(local_search=False),
    "no adaptation": dict(adaptive=False),
    "half-chromosome mutation": dict(half_mutation=True),
    "local-time rank": {},                      # the last two replace the rank of the decoder
    "mean-time rank": {},
}
RANKS = {"local-time rank": rank_local, "mean-time rank": rank_heft}


def work(job):
    variant, seed = job["variant"], job["seed"]
    rank = RANKS[variant](*instance(SCENARIOS[job["scenario"]], seed)) if variant in RANKS else None
    problem = make_problem(job["scenario"], seed, static_rank=rank)
    start = time.perf_counter()
    optimize(problem, DSMA(problem, seed, **VARIANTS[variant]), seed)
    return dict(wall=time.perf_counter() - start, front=problem.front()[0].tolist())


def analyze():
    fronts = {}
    for r in load("ablation"):
        j = r["job"]
        fronts.setdefault((j["scenario"], j["seed"]), {})[j["variant"]] = r["front"]
    quality = {k: front_quality(d) for k, d in sorted(fronts.items()) if len(d) == len(VARIANTS)}
    hv = {(n, v): np.array([q[v][0] for k, q in quality.items() if k[0] == n]) for n in NAMES for v in VARIANTS}
    tests = [(n, v) for n in NAMES for v in VARIANTS if v != "full"]
    p = dict(zip(tests, holm([wilcoxon(hv[(n, "full")], hv[(n, v)]) for n, v in tests])))
    lines = [f"{'scenario':9s} {'variant':26s} {'median HV':>9s} {'feasible':>9s} {'full better':>12s} {'Holm p':>9s}"]
    for n in NAMES:
        for v in VARIANTS:
            x = hv[(n, v)]
            line = f"{n:9s} {v:26s} {np.median(x):9.3f} {int(np.sum(x > 0)):6d}/{len(x):<2d}"
            if v != "full":
                line += f" {int(np.sum(hv[(n, 'full')] > x)):9d}/{len(x):<2d} {p[(n, v)]:9.2g}"
            lines.append(line)
    report("ablation", lines)


def main(args):
    if args[0] == "analyze":
        return analyze()
    run("ablation", [dict(scenario=n, seed=sd, variant=v) for n in NAMES for sd in SEEDS_ABLATION for v in VARIANTS],
        work)


if __name__ == "__main__":
    main(sys.argv[1:]) if len(sys.argv) > 1 else print(__doc__)
