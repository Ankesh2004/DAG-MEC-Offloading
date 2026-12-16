"""
Problem instances: random edge servers, devices and DAG applications, and application deadlines.

`build_instance` is a pure function of its arguments: the same seed always gives the same instance. Deadlines use a
separate random stream, so instances that differ only in the deadline regime share everything else.
"""
import math
import random
from dataclasses import dataclass

from dagmec.equations import MEAN_GAIN, task_durations

SERVICES = ("A", "B", "C", "D", "E", "F", "G", "H")
SERVICES_PER_SERVER = 3
AREA_M = 100
KAPPA = 1e-28                                    # device energy coefficient (J / cycle / Hz^2)

# deadline factor alpha_a ~ U[lo, hi], DL_a = alpha_a * (lower bound on the completion time)
DEADLINE_REGIMES = {"tight": (1.5, 3.0), "loose": (3.0, 6.0), "overload": (1.0, 1.5)}
DEADLINE_SEED_OFFSET = 10_000_019


@dataclass
class Task:
    service: str                                 # required service type
    load: float                                  # workload (CPU cycles)
    size: float                                  # input data (bits)
    feasible: list                               # [0] + ids of the servers that offer the service (0 = local)
    H: float = MEAN_GAIN                         # fading coefficient of the transmission of this task


@dataclass
class Application:
    tasks: list                                  # task ids are the 1-based positions in this list
    deps: dict                                   # {task id: [predecessor ids]}
    f_dev: float                                 # CPU frequency of the device (Hz)
    kappa: float
    loc: tuple                                   # position of the device (m)
    alpha: float = None
    deadline: float = math.inf                   # seconds

    def successors(self):
        succ = {n: [] for n in range(1, len(self.tasks) + 1)}
        for n, preds in self.deps.items():
            for p in preds:
                succ[p].append(n)
        return succ


@dataclass
class Server:
    id: int
    speed: dict                                  # {service: computing capacity (Hz)}
    price: dict                                  # {service: price per cycle}
    loc: tuple


def _random_dag(n_tasks, rng):
    """Every task gets 0 to 3 predecessors among the tasks with a lower index."""
    deps = {}
    for i in range(1, n_tasks + 1):
        k = min(rng.choice([0, 1, 2, 3]), i - 1)
        deps[i] = rng.sample(range(1, i), k)
    return deps


def _random_location(rng):
    return (rng.uniform(0, AREA_M), rng.uniform(0, AREA_M))


def _random_system(n_servers, n_apps, n_tasks, rng):
    servers = {}
    for i in range(1, n_servers + 1):
        services = rng.sample(SERVICES, SERVICES_PER_SERVER)
        speed = [rng.uniform(10e9, 20e9) for _ in services]
        price = [rng.uniform(2e-9, 3e-9) for _ in services]
        servers[i] = Server(i, dict(zip(services, speed)), dict(zip(services, price)), _random_location(rng))
    apps = []
    for _ in range(n_apps):
        tasks = []
        for _ in range(n_tasks):
            service = rng.choice(SERVICES)
            load, size = rng.normalvariate(500e6, 50e6), rng.normalvariate(1000e3, 100e3)
            tasks.append(Task(service, load, size, [0] + [i for i, s in servers.items() if service in s.speed]))
        f_dev = rng.uniform(5e9, 10e9)
        deps = _random_dag(n_tasks, rng)
        apps.append(Application(tasks, deps, f_dev, KAPPA, _random_location(rng)))
    scale = MEAN_GAIN / math.sqrt(math.pi / 2)   # Rayleigh scale that gives the mean MEAN_GAIN
    for app in apps:
        for task in app.tasks:
            task.H = scale * math.sqrt(-2.0 * math.log(1.0 - rng.random()))
    return apps, servers


# ---------------------------------------------------------------------------------------------------------------
# Deadlines
# ---------------------------------------------------------------------------------------------------------------
def longest_path(succ, weight):
    """{n: weight of the longest path from n to the exit of the DAG, including n}."""
    memo = {}

    def visit(n):
        if n not in memo:
            memo[n] = weight[n] + max((visit(k) for k in succ[n]), default=0.0)
        return memo[n]

    return {n: visit(n) for n in succ}


def cp_min(app, servers):
    """Lower bound on the completion time: longest DAG path with every task on its fastest option and no waiting."""
    w = {n: min(sum(task_durations(app, n, m, servers)) for m in task.feasible)
         for n, task in enumerate(app.tasks, start=1)}
    return max(longest_path(app.successors(), w).values())


def serial_bound(app, servers):
    """Second lower bound, binding for wide DAGs: every task occupies the single processor or the single uplink radio
    of the device, so the completion time is at least half the sum of min(local time, upload time)."""
    use = [min(task_durations(app, n, m, servers)[0 if m else 1] for m in task.feasible)
           for n, task in enumerate(app.tasks, start=1)]
    return sum(use) / 2.0


def assign_deadlines(apps, servers, regime, seed, wide=False):
    """DL_a = alpha_a * cp_min(a); with wide=True the larger of cp_min and serial_bound is used."""
    rng = random.Random(seed + DEADLINE_SEED_OFFSET)
    lo, hi = DEADLINE_REGIMES[regime]
    for app in apps:
        app.alpha = lo + (hi - lo) * rng.random()
        bound = cp_min(app, servers)
        if wide:
            bound = max(bound, serial_bound(app, servers))
        app.deadline = app.alpha * bound


def build_instance(n_servers, n_apps, n_tasks, seed, regime="tight", workflow=None):
    """(apps, servers) of one random instance. `workflow`: name of a scientific workflow (dagmec.workflows) whose
    structure replaces the random DAG of every application."""
    apps, servers = _random_system(n_servers, n_apps, n_tasks, random.Random(seed))
    if workflow is not None:
        from dagmec.workflows import apply_workflow
        apply_workflow(apps, workflow)
    assign_deadlines(apps, servers, regime, seed, wide=workflow is not None)
    return apps, servers
