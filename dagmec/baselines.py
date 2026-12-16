"""NSGA-II and NSGA-III with standard operators, and single-solution placement heuristics."""
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.util.ref_dirs import get_reference_directions

from dagmec.dsma import DSMA, ProblemInfo
from dagmec.operators import TwoPointCrossover, UniformMutation

OPTIMIZERS = ("DSMA", "NSGA-II", "NSGA-III")


def make_optimizer(name, problem, seed):
    if name == "DSMA":
        return DSMA(problem, seed)
    ops = dict(sampling=IntegerRandomSampling(), crossover=TwoPointCrossover(prob=0.9), mutation=UniformMutation(),
               eliminate_duplicates=True)
    if name == "NSGA-II":
        return NSGA2(pop_size=100, n_offsprings=100, **ops)
    if name == "NSGA-III":
        return NSGA3(ref_dirs=get_reference_directions("uniform", 3, n_partitions=12), pop_size=92, n_offsprings=92,
                     **ops)
    raise ValueError(name)


def heuristic_profiles(problem):
    """{name: chromosome} of the single-solution heuristics."""
    info = ProblemInfo(problem)
    T = info.tasks
    out = {"HEFT": info.heft(), "min-energy": info.min_energy, "all-local": {t: 0 for t in T},
           "fastest": info.fastest}
    # minimum energy, but an application that misses its deadline is moved to the fastest options
    choice = dict(info.min_energy)
    for a, deadline in info.decoder.deadline.items():
        if problem.decode(info.genes(choice))[0].completion[a] > deadline:
            choice.update({t: info.fastest[t] for t in T if t[0] == a})
    out["deadline-aware"] = choice
    return {name: info.genes(c) for name, c in out.items()}
