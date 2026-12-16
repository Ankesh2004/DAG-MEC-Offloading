"""
Deadline satisfaction of the dispatching rules on the same random offloading profiles (20 per instance).

  scenarios   the 16 scenarios and the two further ones
  apps        nested sweep of the number of applications: the first A of 40 applications
  servers     nested sweep of the number of servers: the first S of 8 servers, 40 applications, 1.5 S sub-channels,
              deadlines of S = 2

Usage: python -m experiments.dispatching run [scenarios|apps|servers ...] | analyze
"""
import random
import sys

import numpy as np

from dagmec.environment import cp_min
from dagmec.metrics import deadline_metrics, holm, wilcoxon
from dagmec.problem import Encoding
from dagmec.scheduling import (Decoder, earliest_deadline_first, hybod, least_slack_first, order_global,
                               order_sequential, rank_heft, rank_local)
from experiments.runner import load, report, run
from experiments.scenarios import CENTRE, FURTHER, MAIN, SCENARIOS, SEEDS, instance, resources

RULES = ("hybod", "LSF", "EDF", "HEFT", "Sequential")
N_PROFILES = 20
PROFILE_SEED_OFFSET = 30_000_001
APPS, SERVERS = (10, 20, 30, 40), (2, 4, 6, 8)


def make_schedulers(apps, servers, cfg):
    """{rule: function X -> schedule}."""
    decoders = {"hybod": Decoder(apps, servers, cfg, hybod), "LSF": Decoder(apps, servers, cfg, least_slack_first),
                "EDF": Decoder(apps, servers, cfg, earliest_deadline_first)}
    orders = {"HEFT": order_global(rank_heft(apps, servers)),
              "Sequential": order_sequential(apps, rank_local(apps, servers))}
    out = {k: d.schedule for k, d in decoders.items()}
    for k, order in orders.items():
        out[k] = lambda X, order=order: decoders["hybod"].schedule_order(X, order)
    return out


def _nested_servers(S, seed):
    """Instance with the first S of 8 servers and the deadlines of the instance with 2 servers."""
    apps, servers = instance(dict(CENTRE, apps=max(APPS), servers=max(SERVERS)), seed)
    options = [[t.feasible for t in app.tasks] for app in apps]

    def restrict(S):
        for app, per_task in zip(apps, options):
            for t, o in zip(app.tasks, per_task):
                t.feasible = [m for m in o if m <= S]
        return {i: servers[i] for i in range(1, S + 1)}

    first = restrict(min(SERVERS))
    for app in apps:
        app.deadline = app.alpha * cp_min(app, first)
    return apps, restrict(S)


def work(job):
    sweep, x, seed = job["sweep"], job["x"], job["seed"]
    if sweep == "scenarios":
        s = SCENARIOS[x]
        apps, servers = instance(s, seed)
    elif sweep == "apps":
        s = CENTRE
        apps, servers = instance(dict(CENTRE, apps=max(APPS)), seed)
        apps = apps[:x]
    else:
        s = dict(CENTRE, channels=int(1.5 * x))
        apps, servers = _nested_servers(x, seed)
    schedulers = make_schedulers(apps, servers, resources(s))
    deadline = {a: app.deadline for a, app in enumerate(apps, start=1)}
    enc, rng = Encoding(apps), random.Random(seed + PROFILE_SEED_OFFSET)
    rows = {k: [] for k in RULES}
    for _ in range(N_PROFILES):
        X = enc.decode([rng.randint(0, u) for u in enc.upper.tolist()])
        for k in RULES:
            rows[k].append(deadline_metrics(schedulers[k](X), deadline))
    return {k: {m: float(np.mean([r[m] for r in rows[k]])) for m in rows[k][0]} for k in RULES}


def rates(records, sweep, x):
    """{rule: R_DL of every instance} of one point of a sweep."""
    rows = [r for r in records if r["job"]["sweep"] == sweep and r["job"]["x"] == x]
    rows.sort(key=lambda r: r["job"]["seed"])
    return {k: np.array([r[k]["R_DL"] for r in rows]) for k in RULES}


def analyze():
    records, lines = load("dispatching"), []
    for title, sweep, xs in (("16 scenarios", "scenarios", MAIN), ("further scenarios", "scenarios", FURTHER),
                             ("applications (nested)", "apps", APPS), ("servers (nested)", "servers", SERVERS)):
        data = {x: rates(records, sweep, x) for x in xs}
        data = {x: d for x, d in data.items() if len(d["hybod"])}
        if not data:
            continue
        lines += [f"== {title}: mean R_DL (%)", f"{'':8s}" + "".join(f"{k:>12s}" for k in RULES)]
        for x, d in data.items():
            lines.append(f"{x!s:8s}" + "".join(f"{100 * d[k].mean():12.1f}" for k in RULES) + f"   n={len(d['hybod'])}")
        lines.append(f"{'mean':8s}" + "".join(f"{100 * np.mean([d[k].mean() for d in data.values()]):12.1f}"
                                               for k in RULES))
        tests = [(x, k) for x in data for k in RULES[1:]]
        p = holm([wilcoxon(data[x]["hybod"], data[x][k]) for x, k in tests])
        for k in RULES[1:]:
            count = dict(better=0, tied=0, worse=0)
            for (x, rule), q in zip(tests, p):
                if rule == k:
                    diff = np.mean(data[x]["hybod"] - data[x][k])
                    count["tied" if q >= 0.05 else "better" if diff > 0 else "worse"] += 1
            lines.append(f"hybod vs {k:10s} " + "  ".join(f"{w} {c}" for w, c in count.items())
                         + f"   (Wilcoxon, Holm over {len(tests)} tests)")
        lines.append("")
    report("dispatching", lines)


def main(args):
    if args[0] == "analyze":
        return analyze()
    sweeps = {"scenarios": list(MAIN) + list(FURTHER), "apps": APPS, "servers": SERVERS}
    run("dispatching", [dict(sweep=w, x=x, seed=sd) for w in (args[1:] or sweeps) for x in sweeps[w] for sd in SEEDS],
        work)


if __name__ == "__main__":
    main(sys.argv[1:]) if len(sys.argv) > 1 else print(__doc__)
