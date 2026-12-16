"""
Two published schedulers for several DAGs on the same processors, used as task orders for a given profile X:

  Rank_Hybd  Z. Yu, W. Shi, "A planner-guided scheduling strategy for multiple workflow applications", ICPP-W 2008.
             One pool of ready tasks; smallest HEFT rank first if the pool holds tasks of several DAGs, otherwise
             largest rank first.
  ULS        K. Cai et al., "Dynamically scheduling deadline-constrained interleaved workflows on heterogeneous
             computing systems", IEEE Trans. Serv. Comput. 18(2), 2025. Tasks by ascending urgency, a weighted sum of
             their sub-deadline and dynamic top level (omega = 0.5, all workflows arrive at time 0).

Both average the durations over the processors, because the processor is not known yet in their setting. The variants
"-X" use the actual durations under X instead.
"""
from dagmec.environment import longest_path
from dagmec.scheduling import mean_durations

LITERATURE = ("Rank_Hybd", "Rank_Hybd-X", "ULS", "ULS-X")


def order_rank_hybd(decoder, weight):
    rank = {}
    for a, succ in decoder.succ.items():
        for n, r in longest_path(succ, weight[a]).items():
            rank[(a, n)] = r
    missing = {t: len(p) for t, p in decoder.preds.items()}
    pool = [t for t, k in missing.items() if k == 0]
    order = []
    while pool:
        sign = 1 if len({a for a, _ in pool}) > 1 else -1
        t = min(pool, key=lambda t: (sign * rank[t], t))
        pool.remove(t)
        order.append(t)
        for k in decoder.succ[t[0]][t[1]]:
            missing[(t[0], k)] -= 1
            if missing[(t[0], k)] == 0:
                pool.append((t[0], k))
    return order


def urgency(succ, preds, weight, deadline, omega=0.5):
    """Urgency of every task of one workflow: omega * sub-deadline + (1 - omega) * top level."""
    top = {}

    def visit(n):
        if n not in top:
            top[n] = max((visit(p) + weight[p] for p in preds[n]), default=0.0)
        return top[n]

    for n in succ:
        visit(n)
    end = max(top[n] + weight[n] for n in succ if not succ[n])
    return {n: omega * ((top[n] + weight[n]) / end * deadline) + (1 - omega) * top[n] for n in succ}


def order_uls(decoder, weight):
    key = {}
    for a, succ in decoder.succ.items():
        preds = {n: decoder.preds[(a, n)] for n in succ}
        for n, u in urgency(succ, preds, weight[a], decoder.deadline[a]).items():
            key[(a, n)] = u
    return sorted(key, key=lambda t: (key[t], t))


class LiteratureScheduler:
    """Same interface as Decoder.schedule for one of LITERATURE; `decoder` provides the resource model."""

    def __init__(self, decoder, name):
        self.decoder, self.under_X = decoder, name.endswith("-X")
        self.make_order = order_rank_hybd if name.startswith("Rank_Hybd") else order_uls
        self.fixed = None
        if not self.under_X:
            weight = {a: mean_durations(app, decoder.servers) for a, app in enumerate(decoder.apps, start=1)}
            self.fixed = self.make_order(decoder, weight)

    def schedule(self, X, full=False):
        order = self.fixed
        if self.under_X:
            weight = {a: {n: sum(self.decoder.dur[(a, n, X[a][n])]) for n in succ}
                      for a, succ in self.decoder.succ.items()}
            order = self.make_order(self.decoder, weight)
        return self.decoder.schedule_order(X, order, full)
