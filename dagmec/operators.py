"""Genetic operators on the integer chromosome."""
import numpy as np
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation


class TwoPointCrossover(Crossover):
    """The segment between two random cut points is exchanged."""

    def __init__(self, prob=0.9):
        super().__init__(2, 2, prob=prob)

    def _do(self, problem, X, **kwargs):
        _, n_matings, n_var = X.shape
        Y = X.copy()
        for k in range(n_matings):
            c1, c2 = sorted(np.random.randint(1, n_var, size=2))
            Y[0, k, c1:c2], Y[1, k, c1:c2] = X[1, k, c1:c2], X[0, k, c1:c2]
        return Y


class UniformMutation(Mutation):
    """Every gene is reset to a random feasible value with probability 1 / n_var (baselines)."""

    def _do(self, problem, X, **kwargs):
        X = X.copy()
        mask = np.random.random(X.shape) < 1.0 / problem.n_var
        new = np.random.randint(problem.xl, problem.xu + 1, size=X.shape)
        X[mask] = new[mask]
        return X


class AdaptiveMutation(Mutation):
    """Every gene is reset with probability mult / n_var; DSMA adapts `mult` during the search."""

    def __init__(self, mult=1.0):
        super().__init__()
        self.mult = mult

    def _do(self, problem, X, **kwargs):
        X = X.copy()
        n = problem.n_var
        for row in X:
            for i in np.where(np.random.random_sample(n) < min(1.0, self.mult / n))[0]:
                row[i] = np.random.randint(problem.xl[i], problem.xu[i] + 1)
        return X


class HalfResetMutation(Mutation):
    """Half of the genes of every offspring are reset (ablation)."""

    mult = 1.0                                     # read and written by the adaptation of DSMA, without effect here

    def _do(self, problem, X, **kwargs):
        X = X.copy()
        for row in X:
            pos = np.random.choice(problem.n_var, size=problem.n_var // 2, replace=False)
            row[pos] = np.random.randint(problem.xl[pos], problem.xu[pos] + 1)
        return X
