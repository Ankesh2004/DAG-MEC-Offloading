"""Evaluation scenarios and the seeds of every experiment."""
from dagmec.environment import build_instance
from dagmec.resources import ResourceConfig
from dagmec.workflows import N_TASKS, WORKFLOWS

# apps, servers, tasks per application, deadline regime, workflow; the other keys are fields of ResourceConfig
CENTRE = dict(apps=20, servers=4, tasks=6, regime="tight", workflow=None, cores=2, channels=6, output_ratio=0.1,
              delta=0.001)


def _centre(**changes):
    return dict(CENTRE, **changes)


# the 16 scenarios: centre and one factor changed at a time
MAIN = {
    "centre": _centre(),
    "A10": _centre(apps=10), "A30": _centre(apps=30), "A40": _centre(apps=40),
    "K1": _centre(cores=1), "K4": _centre(cores=4), "K8": _centre(cores=8),
    "Ninf": _centre(channels=None), "N4": _centre(channels=4), "N2": _centre(channels=2),
    "o0": _centre(output_ratio=0.0), "o0.5": _centre(output_ratio=0.5), "o1": _centre(output_ratio=1.0),
    "d0": _centre(delta=0.0), "d5": _centre(delta=0.005), "d10": _centre(delta=0.010),
}
# two further scenarios, reported separately: the basic model without shared-resource effects, and loose deadlines
FURTHER = {"P": _centre(cores=1, channels=None, output_ratio=0.0, delta=0.0), "loose": _centre(regime="loose")}
WORKFLOW = {name: _centre(apps=10, tasks=N_TASKS, workflow=name) for name in WORKFLOWS}
LARGE = {"L60": _centre(apps=60, servers=8, channels=18), "L100": _centre(apps=100, servers=16, channels=30)}
SCENARIOS = {**MAIN, **FURTHER, **WORKFLOW, **LARGE}

SEEDS = range(1300, 1340)                    # 16 scenarios and the two further ones
SEEDS_CONVERGENCE = range(1300, 1310)
SEEDS_ABLATION = range(1300, 1320)
SEEDS_WORKFLOW = range(1400, 1420)
SEEDS_LARGE = range(1500, 1510)
SEEDS_LITERATURE = range(1100, 1110)
SEED_TIMING = 1600


def instance(s, seed):
    return build_instance(s["servers"], s["apps"], s["tasks"], seed, regime=s["regime"], workflow=s["workflow"])


def resources(s):
    return ResourceConfig(cores=s["cores"], channels=s["channels"], output_ratio=s["output_ratio"], delta=s["delta"])
