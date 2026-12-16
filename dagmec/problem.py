"""
Optimization problem: min (E, C, T) subject to all application deadlines.

A chromosome has one integer gene per task (the tasks of application 1, then application 2, ...). Gene g is a
position in the feasible list [0, e_1, ..., e_q] of its task, so every chromosome respects the service types.
Deadline misses are handled with Deb's feasibility rules on V = sum_a max(0, T_a / DL_a - 1).

Every optimizer gets the same budget of decoded profiles, whatever mechanism decodes them. A repeated chromosome is
taken from the cache and not counted again.
"""
import random

import numpy as np
from pymoo.core.problem import Problem
from pymoo.core.termination import Termination
from pymoo.optimize import minimize

from dagmec.metrics import nondominated

BUDGET = 10_000


class Encoding:
    def __init__(self, apps):
        self.tasks = [(a, n) for a, app in enumerate(apps, start=1) for n in range(1, len(app.tasks) + 1)]
        self.options = [apps[a - 1].tasks[n - 1].feasible for a, n in self.tasks]
        self.n_var = len(self.tasks)
        self.upper = np.array([len(o) - 1 for o in self.options], dtype=int)

    def decode(self, genes):
        X = {}
        for (a, n), options, g in zip(self.tasks, self.options, genes):
            X.setdefault(a, {})[n] = options[int(g)]
        return X

    def encode(self, X):
        return np.array([o.index(X[a][n]) for (a, n), o in zip(self.tasks, self.options)], dtype=int)

    def random(self, rng):
        return np.array([rng.randint(0, u + 1) for u in self.upper], dtype=int)


def violation(schedule, deadline):
    """V: total tardiness, each application relative to its deadline."""
    return sum(max(0.0, t / deadline[a] - 1.0) for a, t in schedule.completion.items())


class OffloadingProblem(Problem):
    def __init__(self, decoder):
        """decoder: any object with `schedule(X)`, normally dagmec.scheduling.Decoder."""
        self.decoder = decoder
        self.base = getattr(decoder, "decoder", decoder)            # resource model behind a LiteratureScheduler
        self.enc = Encoding(self.base.apps)
        self.cache, self.archive, self.genes = {}, [], []           # archive rows: (E, C, T, V)
        super().__init__(n_var=self.enc.n_var, n_obj=3, n_ieq_constr=1, xl=np.zeros(self.enc.n_var, dtype=int),
                         xu=self.enc.upper, vtype=int)

    @property
    def n_decodes(self):
        return len(self.archive)

    def decode(self, genes):
        """(schedule, V) of a chromosome."""
        genes = np.asarray(genes, dtype=np.int64)
        key = genes.tobytes()
        if key not in self.cache:
            s = self.decoder.schedule(self.enc.decode(genes))
            v = violation(s, self.base.deadline)
            self.cache[key] = (s, v)
            self.archive.append((s.energy, s.cost, s.makespan, v))
            self.genes.append(genes.copy())
        return self.cache[key]

    def _evaluate(self, G, out, *args, **kwargs):
        results = [self.decode(g) for g in G]
        out["F"] = np.array([[s.energy, s.cost, s.makespan] for s, _ in results], float)
        out["G"] = np.array([[v] for _, v in results], float)

    def front(self, budget=BUDGET):
        """Deadline-feasible non-dominated points (E, C, T) of the first `budget` decoded profiles, with their
        chromosomes."""
        A = np.asarray(self.archive[:budget], float)
        feasible = np.where(A[:, 3] <= 0)[0]
        if not len(feasible):
            return np.empty((0, 3)), []
        best = {tuple(p) for p in nondominated(A[feasible, :3])}
        keep, seen = [], set()
        for i in feasible:
            p = tuple(A[i, :3])
            if p in best and p not in seen:
                seen.add(p)
                keep.append(i)
        return A[keep, :3], [self.genes[i] for i in keep]


class DecodeBudget(Termination):
    def __init__(self, budget):
        super().__init__()
        self.budget = budget

    def _update(self, algorithm):
        return algorithm.problem.n_decodes / self.budget


def optimize(problem, algorithm, seed, budget=BUDGET):
    """Run `algorithm` until `budget` profiles are decoded; the results are in problem.archive and problem.front().

    The run depends only on the seed. pymoo 0.6.1.3 seeds NumPy's global generator itself; later versions do not, and
    give operators that are called without a generator a fresh unseeded one, so both are set here."""
    np.random.seed(seed)
    random.seed(seed)
    for op in (getattr(algorithm, "mating", None), getattr(algorithm, "survival", None)):
        if op is not None:
            op.do = _with_generator(op.do, algorithm)
    minimize(problem, algorithm, termination=DecodeBudget(budget), seed=seed, verbose=False, copy_algorithm=False)
    return problem


def _with_generator(do, algorithm):
    def wrapped(*args, **kwargs):
        rng = getattr(algorithm, "random_state", None)
        if rng is not None and kwargs.get("random_state") is None:
            kwargs["random_state"] = rng
        return do(*args, **kwargs)
    return wrapped
