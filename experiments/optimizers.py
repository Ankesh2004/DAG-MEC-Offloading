"""
DSMA, NSGA-II and NSGA-III with the same decoder and budget.

  scenarios   the 16 scenarios and the two further ones, 40 instances each
  workflows   four scientific workflow DAGs, 20 instances each
  large       60 applications on 8 servers and 100 applications on 16 servers, 10 instances each

Usage: python -m experiments.optimizers run scenarios|workflows|large [scenario ...]
       python -m experiments.optimizers analyze scenarios|workflows|large
"""
import sys
import time

import numpy as np

from dagmec.baselines import OPTIMIZERS, heuristic_profiles, make_optimizer
from dagmec.metrics import fairness, front_quality, holm, is_dominated, wilcoxon
from dagmec.problem import OffloadingProblem, optimize
from dagmec.scheduling import Decoder
from experiments.runner import load, report, run
from experiments.scenarios import (FURTHER, LARGE, MAIN, SCENARIOS, SEEDS, SEEDS_LARGE, SEEDS_WORKFLOW, WORKFLOW,
                                   instance, resources)

STAGES = {"scenarios": ({**MAIN, **FURTHER}, SEEDS), "workflows": (WORKFLOW, SEEDS_WORKFLOW),
          "large": (LARGE, SEEDS_LARGE)}


def make_problem(scenario, seed, **decoder_options):
    s = SCENARIOS[scenario]
    return OffloadingProblem(Decoder(*instance(s, seed), resources(s), **decoder_options))


def work(job):
    problem = make_problem(job["scenario"], job["seed"])
    start = time.perf_counter()
    optimize(problem, make_optimizer(job["method"], problem, job["seed"]), job["seed"])
    wall = time.perf_counter() - start
    front, genes = problem.front()
    out = dict(wall=wall, front=front.tolist(),
               **fairness([problem.decode(g)[0] for g in genes], problem.base.deadline))
    if job["method"] == "DSMA":
        single = make_problem(job["scenario"], job["seed"])
        out["heuristics"] = {}
        for name, g in heuristic_profiles(single).items():
            s, v = single.decode(g)
            out["heuristics"][name] = [s.energy, s.cost, s.makespan, v]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------------------------
def cases(records):
    """{scenario: {seed: {method: record}}} of the instances for which every method has a result."""
    out = {}
    for r in records:
        j = r["job"]
        out.setdefault(j["scenario"], {}).setdefault(j["seed"], {})[j["method"]] = r
    return {n: {sd: d for sd, d in sorted(c.items()) if len(d) == len(OPTIMIZERS)} for n, c in out.items()}


def quality(case):
    """{method: (array of HV, array of IGD+)} over the instances of one scenario."""
    q = [front_quality({m: d[m]["front"] for m in OPTIMIZERS}) for d in case.values()]
    return {m: tuple(np.array([x[m][i] for x in q]) for i in (0, 1)) for m in OPTIMIZERS}


def _summary(x, statistic=np.mean):
    """Statistic of the defined values (nan if there are none)."""
    x = [v for v in x if v is not None and np.isfinite(v)]
    return statistic(x) if x else np.nan


def _method_rows(names, C, Q):
    yield f"{'':12s} {'method':9s} {'HV':>7s} {'IGD+':>8s} {'feasible':>9s} {'Jain':>7s} {'rho':>6s} {'time (s)':>9s}"
    for n in names:
        for m in OPTIMIZERS:
            rows, (hv, igd) = [d[m] for d in C[n].values()], Q[n][m]
            yield (f"{n:12s} {m:9s} {np.median(hv):7.3f} {_summary(igd, np.median):8.4f} "
                   f"{sum(len(r['front']) > 0 for r in rows):6d}/{len(rows):<2d} {_summary(r['jain'] for r in rows):7.3f} "
                   f"{_summary(r['rho'] for r in rows):+6.2f} {np.median([r['wall'] for r in rows]):9.0f}")


def _test_rows(names, Q):
    tests = [(n, m) for n in names for m in OPTIMIZERS[1:]]
    for i, label, sign in ((0, "HV", 1), (1, "IGD+", -1)):
        p = holm([wilcoxon(Q[n]["DSMA"][i], Q[n][m][i]) for n, m in tests])
        yield f"-- {label}: median paired difference DSMA - baseline, wins/losses of DSMA, Holm-corrected p"
        for (n, m), q in zip(tests, p):
            d = Q[n]["DSMA"][i] - Q[n][m][i]
            yield (f"   {n:12s} vs {m:8s} {_summary(d, np.median):+.4f}  {int(np.sum(sign * d > 0)):2d}/"
                   f"{int(np.sum(sign * d < 0)):<2d}  {q:.2g}")


def _gain_rows(names, Q):
    for m in OPTIMIZERS[1:]:
        base = {n: np.median(Q[n][m][0]) for n in names}
        gain = {n: 100 * (np.median(Q[n]["DSMA"][0]) / b - 1) for n, b in base.items() if b > 0}
        if gain:
            v = list(gain.values())
            yield (f"-- gain in median HV over {m} (%): mean {np.mean(v):.1f}, median {np.median(v):.1f}   "
                   + "  ".join(f"{n} {g:.1f}" for n, g in gain.items()))


def _heuristic_rows(names, C):
    yield "-- heuristics: feasible instances (%), and share of these dominated by the DSMA front (%); scenario means"
    for h in next(iter(C[names[0]].values()))["DSMA"]["heuristics"]:
        feasible, dominated = [], []
        for n in names:
            rows = [d["DSMA"] for d in C[n].values()]
            ok = [r for r in rows if r["heuristics"][h][3] <= 0]
            feasible.append(100 * len(ok) / len(rows))
            if ok:
                dominated.append(100 * np.mean([is_dominated(r["heuristics"][h][:3], r["front"]) for r in ok]))
        yield f"   {h:15s} {np.mean(feasible):6.1f} {_summary(dominated):6.1f}"


def _section(title, names, C):
    names = [n for n in names if C.get(n)]
    if not names:
        return []
    Q = {n: quality(C[n]) for n in names}
    return [f"== {title}", *_method_rows(names, C, Q), *_test_rows(names, Q), *_gain_rows(names, Q),
            *_heuristic_rows(names, C), ""]


def analyze(stage):
    C = cases(load(f"optimizers_{stage}"))
    groups = {"16 scenarios": MAIN, "further scenarios": FURTHER} if stage == "scenarios" else {stage: STAGES[stage][0]}
    report(f"optimizers_{stage}", [line for title, names in groups.items() for line in _section(title, names, C)])


def main(args):
    stage = args[1]
    if args[0] == "analyze":
        return analyze(stage)
    names, seeds = STAGES[stage]
    jobs = [dict(scenario=n, seed=sd, method=m) for n in (args[2:] or names) for sd in seeds for m in OPTIMIZERS]
    run(f"optimizers_{stage}", sorted(jobs, key=lambda j: -SCENARIOS[j["scenario"]]["apps"]), work)


if __name__ == "__main__":
    main(sys.argv[1:]) if len(sys.argv) > 2 else print(__doc__)
