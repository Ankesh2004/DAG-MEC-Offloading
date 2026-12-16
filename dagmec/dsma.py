"""
DSMA, the Deadline-Slack-aware Memetic Algorithm: NSGA-II with the feasibility rules, extended with

  seeding         10% of the initial population: four anchors (all-local, minimum energy, HEFT, all-fastest) and
                  greedy profiles spread along the energy-cost trade-off
  pre-screening   2N offspring per generation; the better half on (E, C, T_hat) is decoded. E and C are exact,
                  T_hat is the longest DAG path without waiting
  local search    every few generations, four moves on up to four non-dominated feasible solutions
  adaptation      mutation rate and local-search period follow the diversity and feasibility of the population

Each mechanism has a switch for the ablation study.
"""
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.population import Population
from pymoo.core.sampling import Sampling
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from dagmec.environment import longest_path
from dagmec.operators import AdaptiveMutation, HalfResetMutation, TwoPointCrossover

SEED_SHARE = 0.10                    # seeded share of the initial population
TIGHT = 0.5                          # an application is tight if its fastest critical path is >= 0.5 DL_a
LOW_DIVERSITY = 0.10
MULT_RANGE = (0.5, 4.0)              # range of the mutation multiplier
LS_PERIOD, LS_PERIOD_INTENSE = 5, 3  # generations between two local searches
LS_SOLUTIONS = 4                     # solutions improved per local search


class ProblemInfo:
    """Per-task options and critical paths used by the problem-specific mechanisms."""

    def __init__(self, problem):
        d = problem.base
        self.decoder, self.enc = d, problem.enc
        self.tasks = self.enc.tasks                                   # gene order
        self.options = dict(zip(self.tasks, self.enc.options))
        self.position = {t: i for i, t in enumerate(self.tasks)}
        self.energy = {t: {m: d.energy[t + (m,)] for m in self.options[t]} for t in self.tasks}
        self.cost = {t: {m: d.cost[t + (m,)] for m in self.options[t]} for t in self.tasks}
        duration = {t: {m: sum(d.dur[t + (m,)]) for m in self.options[t]} for t in self.tasks}
        self.fastest = {t: min(v, key=lambda m: (v[m], m)) for t, v in duration.items()}
        self.min_energy = {t: min(v, key=lambda m: (v[m], m)) for t, v in self.energy.items()}
        self.critical, self.tightness = {}, {}                        # {a: critical tasks}, {a: path / deadline}
        for a, succ in d.succ.items():
            path = longest_path(succ, {n: duration[(a, n)][self.fastest[(a, n)]] for n in succ})
            n = max(path, key=lambda k: (path[k], -k))
            self.tightness[a] = path[n] / d.deadline[a]
            critical = {n}
            while succ[n]:
                n = max(succ[n], key=lambda k: (path[k], -k))
                critical.add(n)
            self.critical[a] = [(a, k) for k in succ if k in critical]

    def genes(self, choice):
        """Chromosome of {task: processor}."""
        return np.array([self.options[t].index(choice[t]) for t in self.tasks], dtype=int)

    def heft(self):
        X = self.decoder.heft_profile()
        return {(a, n): X[a][n] for a, n in self.tasks}


# ---------------------------------------------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------------------------------------------
def seed_profiles(info, n_seed):
    """The four anchors and n_seed - 4 greedy profiles minimizing lam * E + (1 - lam) * C (normalized per task), with
    the tasks of tight applications on their fastest options."""
    def spread(v):
        return (max(v.values()) - min(v.values())) or 1.0

    T = info.tasks
    profiles = [{t: 0 for t in T}, info.min_energy, info.heft(), info.fastest]
    for lam in np.linspace(0, 1, n_seed - len(profiles) + 2)[1:-1]:
        choice = {}
        for t in T:
            E, C = info.energy[t], info.cost[t]
            dE, dC = spread(E), spread(C)
            choice[t] = info.fastest[t] if info.tightness[t[0]] >= TIGHT else \
                min(info.options[t], key=lambda m: (lam * E[m] / dE + (1 - lam) * C[m] / dC, m))
        profiles.append(choice)
    return np.array([info.genes(c) for c in profiles])


class SeededSampling(Sampling):
    def __init__(self, info, seed):
        super().__init__()
        self.info, self.seed = info, seed

    def _do(self, problem, n_samples, **kwargs):
        rng = np.random.RandomState(self.seed)
        S = seed_profiles(self.info, max(5, int(round(SEED_SHARE * n_samples))))
        R = np.column_stack([rng.randint(problem.xl[i], problem.xu[i] + 1, size=n_samples - len(S))
                             for i in range(problem.n_var)])
        return np.vstack([S, R])


# ---------------------------------------------------------------------------------------------------------------
# Pre-screening
# ---------------------------------------------------------------------------------------------------------------
class Surrogate:
    """(E, C, T_hat) of many chromosomes at once, without building a schedule."""

    def __init__(self, info):
        d = info.decoder
        pos = info.position
        self.has_output = d.has_output

        def table(value):
            return [np.array([value(t + (m,)) for m in info.options[t]]) for t in info.tasks]

        self.energy, self.cost = table(lambda k: d.energy[k]), table(lambda k: d.cost[k])
        self.e_rx, self.duration = table(lambda k: d.e_rx[k]), table(lambda k: sum(d.dur[k]))
        self.succ = [[pos[(a, k)] for k in d.succ[a][n]] for a, n in info.tasks]
        self.order = []                                               # every task after all of its successors
        seen = set()

        def visit(i):
            if i not in seen:
                seen.add(i)
                for k in self.succ[i]:
                    visit(k)
                self.order.append(i)

        for i in range(len(info.tasks)):
            visit(i)

    def __call__(self, G):
        G = np.asarray(G, dtype=np.int64)
        n = G.shape[1]
        E, C, path = np.zeros(len(G)), np.zeros(len(G)), np.empty(G.shape)
        for i in range(n):
            E = E + self.energy[i][G[:, i]]
            C = C + self.cost[i][G[:, i]]
        if self.has_output:                                           # energy of receiving the outputs
            edge = G > 0
            for i in range(n):
                wanted = np.any(~edge[:, self.succ[i]], axis=1) if self.succ[i] else True
                E = E + np.where(edge[:, i] & wanted, self.e_rx[i][G[:, i]], 0.0)
        for i in self.order:
            after = path[:, self.succ[i]].max(axis=1) if self.succ[i] else 0.0
            path[:, i] = self.duration[i][G[:, i]] + after
        return np.column_stack([E, C, path.max(axis=1)])


def crowding(F):
    if len(F) <= 2:
        return np.full(len(F), np.inf)
    d = np.zeros(len(F))
    for k in range(F.shape[1]):
        o = np.argsort(F[:, k])
        span = F[o[-1], k] - F[o[0], k] or 1.0
        d[o[0]] = d[o[-1]] = np.inf
        d[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / span
    return d


def select_best(F, n_keep):
    """Indices of n_keep rows by non-dominated sorting and crowding distance."""
    keep = []
    for front in NonDominatedSorting().do(F):
        front = list(front)
        if len(keep) + len(front) > n_keep:
            keep += [front[i] for i in np.argsort(-crowding(F[front]))[:n_keep - len(keep)]]
            break
        keep += front
    return np.array(keep, dtype=int)


# ---------------------------------------------------------------------------------------------------------------
# Algorithm
# ---------------------------------------------------------------------------------------------------------------
class DSMA(NSGA2):
    def __init__(self, problem, seed, pop_size=100, seeding=True, prescreening=True, local_search=True, adaptive=True,
                 half_mutation=False):
        self.info = ProblemInfo(problem)
        self.prescreening, self.local_search, self.adaptive = prescreening, local_search, adaptive
        self.surrogate = Surrogate(self.info)
        self.ls_period = LS_PERIOD
        super().__init__(pop_size=pop_size, n_offsprings=pop_size, eliminate_duplicates=True,
                         sampling=SeededSampling(self.info, seed) if seeding else IntegerRandomSampling(),
                         crossover=TwoPointCrossover(prob=0.9),
                         mutation=HalfResetMutation() if half_mutation else AdaptiveMutation())

    def _infill(self):
        if not self.prescreening:
            return super()._infill()
        off = self.mating.do(self.problem, self.pop, 2 * self.n_offsprings, algorithm=self)
        if len(off) <= self.n_offsprings:
            return off
        return off[select_best(self.surrogate(off.get("X")), self.n_offsprings)]

    def _advance(self, infills=None, **kwargs):
        super()._advance(infills=infills, **kwargs)
        X = self.pop.get("X").astype(int)
        pairs = np.random.randint(len(X), size=(30, 2))
        diversity = float(np.mean([np.mean(X[i] != X[j]) for i, j in pairs]))
        if self.adaptive:
            feasible = float(np.mean(self.pop.get("CV")[:, 0] <= 0))
            low = diversity < LOW_DIVERSITY
            mutation = self.mating.mutation
            mutation.mult = float(np.clip(mutation.mult * (1.2 if low else 0.9), *MULT_RANGE))
            self.ls_period = LS_PERIOD_INTENSE if (feasible >= 0.9 and low) else LS_PERIOD
        if self.local_search and self.n_gen % self.ls_period == 0:
            self._local_search()

    def _local_search(self):
        X, CV, rank = self.pop.get("X").astype(int), self.pop.get("CV")[:, 0], self.pop.get("rank")
        candidates = [i for i in range(len(X)) if CV[i] <= 0 and rank[i] == 0]
        if not candidates:
            return
        np.random.shuffle(candidates)
        new = []
        for i in candidates[:LS_SOLUTIONS]:
            new += [g for g in self._moves(X[i]) if not np.array_equal(g, X[i])]
        if not new:
            return
        off = Population.new(X=np.array(new))
        self.evaluator.eval(self.problem, off, algorithm=self)
        self.pop = self.survival.do(self.problem, Population.merge(self.pop, off), n_survive=self.pop_size,
                                    algorithm=self)

    def _moves(self, base):
        """One neighbour per objective (T, E, C) and a random two-gene change."""
        info = self.info

        def moved(task, processor):
            g = base.copy()
            g[info.position[task]] = info.options[task].index(processor)
            return g

        def pick(tasks):
            return tasks[np.random.randint(len(tasks))]

        completion = self.problem.decode(base)[0].completion
        t = pick(info.critical[max(completion, key=completion.get)])  # critical task of the latest application
        yield moved(t, info.fastest[t])
        t = pick(info.tasks)
        yield moved(t, info.min_energy[t])
        edge = [t for t, g in zip(info.tasks, base) if g > 0]
        if edge:
            yield moved(pick(edge), 0)
        g = base.copy()
        for _ in range(2):
            j = np.random.randint(len(g))
            g[j] = np.random.randint(0, self.problem.xu[j] + 1)
        yield g
