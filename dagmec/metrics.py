"""Quality of Pareto fronts, deadline satisfaction and fairness of schedules, and statistics."""
import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy import stats

REFERENCE = 1.1                                     # hypervolume reference point (1.1, 1.1, 1.1)


# ---------------------------------------------------------------------------------------------------------------
# Fronts
# ---------------------------------------------------------------------------------------------------------------
def nondominated(F):
    F = np.unique(np.asarray(F, float).reshape(-1, 3), axis=0)
    return F[NonDominatedSorting().do(F, only_non_dominated_front=True)] if len(F) else F


def front_quality(fronts):
    """{name: (HV, IGD+)} of several fronts of one instance. The objectives are normalized to [0, 1] with the minimum and
    maximum over all fronts; IGD+ is measured to the non-dominated union. An empty front has HV 0 and IGD+ nan."""
    fronts = {k: np.asarray(F, float).reshape(-1, 3) for k, F in fronts.items()}
    union = np.vstack(list(fronts.values()))
    if not len(union):
        return {k: (0.0, np.nan) for k in fronts}
    lo, hi = union.min(axis=0), union.max(axis=0)
    scale = np.where(hi - lo > 0, hi - lo, 1.0)
    hv, igd = HV(ref_point=np.full(3, REFERENCE)), IGDPlus(nondominated((union - lo) / scale))
    return {k: (float(hv((F - lo) / scale)), float(igd((F - lo) / scale))) if len(F) else (0.0, np.nan)
            for k, F in fronts.items()}


def is_dominated(p, F):
    F = np.asarray(F, float).reshape(-1, 3)
    return bool(np.any(np.all(F <= p, axis=1) & np.any(F < p, axis=1)))


# ---------------------------------------------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------------------------------------------
def deadline_metrics(schedule, deadline):
    """Deadline satisfaction rate, whether all deadlines are met, normalized tardiness, and makespan."""
    ratio = [t / deadline[a] for a, t in schedule.completion.items()]
    met = [t <= deadline[a] + 1e-12 for a, t in schedule.completion.items()]
    return dict(R_DL=sum(met) / len(met), all_met=float(all(met)), tardiness=sum(max(0.0, r - 1.0) for r in ratio),
                makespan=schedule.makespan)


def jain(x):
    x = np.asarray(x, float)
    return float(x.sum() ** 2 / (len(x) * (x * x).sum()))


def fairness(schedules, deadline):
    """Mean over the schedules of Jain's index of T_a / DL_a, and its Spearman correlation with the makespan."""
    J = [jain([t / deadline[a] for a, t in s.completion.items()]) for s in schedules]
    T = [s.makespan for s in schedules]
    rho = float(stats.spearmanr(T, J)[0]) if len(T) >= 3 and np.ptp(T) > 0 and np.ptp(J) > 0 else None
    return dict(jain=float(np.mean(J)) if J else None, rho=rho)


# ---------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------
def wilcoxon(a, b):
    """p-value of the two-sided Wilcoxon signed-rank test over the pairs in which both values exist."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 2 or not np.any(a[ok] != b[ok]):
        return 1.0
    return float(stats.wilcoxon(a[ok], b[ok]).pvalue)


def holm(p):
    """Holm-corrected p-values."""
    p = np.asarray(p, float)
    out, running = np.empty(len(p)), 0.0
    for k, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - k) * p[i])
        out[i] = min(1.0, running)
    return out


def bootstrap_ci(x, rng, statistic, n=2000):
    """95% bootstrap confidence interval of statistic(samples, axis=1)."""
    x = np.asarray(x, float)
    values = statistic(x[rng.randint(0, len(x), size=(n, len(x)))], axis=1)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
