"""
hybod against classic and published schedulers on the basic model (no shared-resource effects): 4 to 8 servers with 10
applications and 10 to 18 applications with 4 servers, 10 instances each, tight and overload deadlines.

  schedule    every scheduler on the same 50 random profiles per instance
  optimize    every scheduler as the decoder inside NSGA-II

Usage: python -m experiments.literature run schedule|optimize
       python -m experiments.literature analyze schedule|optimize
"""
import sys
from types import SimpleNamespace

import numpy as np

from dagmec.baselines import make_optimizer
from dagmec.environment import build_instance
from dagmec.literature import LITERATURE, LiteratureScheduler
from dagmec.metrics import deadline_metrics, front_quality, holm, wilcoxon
from dagmec.problem import Encoding, OffloadingProblem, optimize
from dagmec.resources import ResourceConfig
from dagmec.scheduling import Decoder
from experiments.dispatching import RULES, make_schedulers
from experiments.runner import load, report, run
from experiments.scenarios import SEEDS_LITERATURE

SCHEDULERS = RULES + LITERATURE
SIZES = sorted({(s, 10) for s in range(4, 9)} | {(4, a) for a in range(10, 20, 2)})     # (servers, applications)
REGIMES = ("tight", "overload")
N_PROFILES = 50


def _schedulers(job):
    """The resource model of the instance and {name: object with `schedule` and `decoder`}."""
    apps, servers = build_instance(job["servers"], job["apps"], 6, job["seed"], regime=job["regime"])
    decoder = Decoder(apps, servers)
    out = {k: SimpleNamespace(schedule=f, decoder=decoder)
           for k, f in make_schedulers(apps, servers, ResourceConfig()).items()}
    out.update({name: LiteratureScheduler(decoder, name) for name in LITERATURE})
    return decoder, out


def work_schedule(job):
    decoder, schedulers = _schedulers(job)
    enc, rng = Encoding(decoder.apps), np.random.RandomState(job["seed"])
    profiles = [enc.decode(enc.random(rng)) for _ in range(N_PROFILES)]
    out = {}
    for k, s in schedulers.items():
        rows = [deadline_metrics(s.schedule(X), decoder.deadline) for X in profiles]
        out[k] = {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
    return out


def work_optimize(job):
    _, schedulers = _schedulers(job)
    problem = OffloadingProblem(schedulers[job["scheduler"]])
    optimize(problem, make_optimizer("NSGA-II", problem, job["seed"]), job["seed"])
    return dict(front=problem.front()[0].tolist(), min_violation=min(a[3] for a in problem.archive))


def _compare(label, values, higher_is_better):
    """values: {scheduler: array over the instances}."""
    others = [k for k in SCHEDULERS if k != "hybod"]
    p = holm([wilcoxon(values["hybod"], values[k]) for k in others])
    sign = 1 if higher_is_better else -1
    lines = [f"-- {label}: hybod {np.mean(values['hybod']):.4f}"]
    for k, q in zip(others, p):
        d = sign * (values["hybod"] - values[k])
        lines.append(f"   {k:12s} {np.mean(values[k]):.4f}   hybod better/worse {int(np.sum(d > 1e-12)):2d}/"
                     f"{int(np.sum(d < -1e-12)):<2d} of {len(d)}   Holm p {q:.2g}")
    return lines


def analyze_schedule():
    records, lines = load("literature_schedule"), []
    for regime in REGIMES:
        rows = [r for r in records if r["job"]["regime"] == regime]
        if not rows:
            continue
        lines.append(f"== random profiles, {regime} deadlines, {len(rows)} instances (means)")
        for metric, label, up in (("R_DL", "deadline satisfaction rate", True), ("all_met", "all deadlines met", True),
                                  ("tardiness", "normalized tardiness", False), ("makespan", "makespan (s)", False)):
            lines += _compare(label, {k: np.array([r[k][metric] for r in rows]) for k in SCHEDULERS}, up)
    report("literature_schedule", lines)


def analyze_optimize():
    records, lines = load("literature_optimize"), []
    for regime in REGIMES:
        by = {}
        for r in records:
            j = r["job"]
            if j["regime"] == regime:
                by.setdefault((j["servers"], j["apps"], j["seed"]), {})[j["scheduler"]] = r
        by = [d for d in by.values() if len(d) == len(SCHEDULERS)]
        if not by:
            continue
        lines.append(f"== decoder inside NSGA-II, {regime} deadlines, {len(by)} instances")
        lines.append("instances with a feasible profile: "
                     + ", ".join(f"{k} {sum(len(d[k]['front']) > 0 for d in by)}" for k in SCHEDULERS))
        hv = [front_quality({k: d[k]["front"] for k in SCHEDULERS}) for d in by]
        lines += _compare("normalized HV", {k: np.array([q[k][0] for q in hv]) for k in SCHEDULERS}, True)
        lines += _compare("least violation V", {k: np.array([d[k]["min_violation"] for d in by]) for k in SCHEDULERS},
                          False)
    report("literature_optimize", lines)


def main(args):
    step, stage = args
    if step == "analyze":
        return analyze_schedule() if stage == "schedule" else analyze_optimize()
    jobs = [dict(servers=s, apps=a, seed=sd, regime=rg) for rg in REGIMES for s, a in SIZES for sd in SEEDS_LITERATURE]
    if stage == "schedule":
        run("literature_schedule", jobs, work_schedule)
    else:
        run("literature_optimize", [dict(j, scheduler=k) for j in jobs for k in SCHEDULERS], work_optimize)


if __name__ == "__main__":
    main(sys.argv[1:]) if len(sys.argv) == 3 else print(__doc__)
