"""
Decoder: offloading profile X -> schedule, with the dispatching rule hybod (hybrid dispatching with overload demotion).

X = {application: {task: processor}}, applications and tasks numbered from 1, processor 0 = local execution.

Resources: the processor, uplink radio and downlink of every device (one operation at a time), the uplink
sub-channels shared by all devices, and the cores of every server. A task takes, among the cores (sub-channels) that
are free when it is ready, the one that became free last; if none is free, the one that becomes free first.

Dispatching follows Giffler-Thompson: the ready task with the earliest finish time c* identifies a processor, the
ready tasks that could start on it before c* form the conflict set, and a priority rule picks one of them.
"""
import math
from dataclasses import dataclass, field

from dagmec.environment import longest_path
from dagmec.equations import TX_POWER_W, local_energy, task_durations
from dagmec.resources import ResourceConfig, downlink_rate

THETA = 0.20                 # threshold of the at-risk class, relative to the deadline


# ---------------------------------------------------------------------------------------------------------------
# Priority rules of the conflict set (smallest value first; ties: largest rank, then application and task index)
# ---------------------------------------------------------------------------------------------------------------
def hybod(slack, rank, deadline, theta=THETA):
    """At risk (least slack) before safe (largest rank) before hopeless (least slack)."""
    if slack < 0:
        return (2, slack)
    if slack / deadline < theta:
        return (0, slack)
    return (1, -rank)


def least_slack_first(slack, rank, deadline):
    return slack


def earliest_deadline_first(slack, rank, deadline):
    return deadline


# ---------------------------------------------------------------------------------------------------------------
# Ranks and static task orders
# ---------------------------------------------------------------------------------------------------------------
def rank_local(apps, servers):
    """Upward rank with local computation times: {a: {n: rank}}."""
    return {a: longest_path(app.successors(), {n: t.load / app.f_dev for n, t in enumerate(app.tasks, 1)})
            for a, app in enumerate(apps, start=1)}


def mean_durations(app, servers):
    """Mean of upload + computation time over the feasible processors of every task."""
    out = {}
    for n, task in enumerate(app.tasks, start=1):
        options = [sum(task_durations(app, n, m, servers)) for m in task.feasible]
        out[n] = sum(options) / len(options)
    return out


def rank_heft(apps, servers):
    """Upward rank of HEFT (Topcuoglu et al., 2002) with mean durations."""
    return {a: longest_path(app.successors(), mean_durations(app, servers)) for a, app in enumerate(apps, start=1)}


def order_sequential(apps, rank):
    """Applications one after another by ascending deadline, the tasks of an application by descending rank."""
    out = []
    for a in sorted(rank, key=lambda a: apps[a - 1].deadline):
        out += [(a, n) for n in sorted(rank[a], key=lambda n: -rank[a][n])]
    return out


def order_global(rank):
    """The tasks of all applications by descending rank."""
    return sorted(((a, n) for a in rank for n in rank[a]), key=lambda t: (-rank[t[0]][t[1]], t[0], t[1]))


# ---------------------------------------------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Schedule:
    energy: float                                 # device energy E (J)
    cost: float                                   # edge computation cost C
    makespan: float                               # T = max_a T_a (s)
    completion: dict                              # {a: T_a}
    tasks: dict = field(default_factory=dict)     # {(a, n): timing of the task}, filled on request


def _pick(units, ready):
    """(index, start time) of the best-fitting unit of a resource for a request at time `ready`."""
    best, free = -1, 0.0
    for k, v in enumerate(units):
        if v <= ready and (best < 0 or v > free):
            best, free = k, v
    if best < 0:
        free = min(units)
        best = units.index(free)
    return best, (free if free > ready else ready)


@dataclass
class _Placement:
    start: float
    finish: float
    processor: tuple                              # ("device", a) or ("server", id, core)
    ready: float                                  # arrival of the last input
    tx_start: float = None
    tx_finish: float = None
    channel: int = None
    tx_request: float = None                      # time from which the upload could use a sub-channel


class _State:
    """Availability of every resource and the timing of the scheduled tasks."""

    def __init__(self, decoder):
        self.device, self.radio, self.downlink = {}, {}, {}
        self.cores = {e: [0.0] * decoder.cfg.cores for e in decoder.servers}
        self.channels = [0.0] * decoder.cfg.channels if decoder.cfg.channels is not None else None
        self.finish, self.dl_start, self.dl_finish = {}, {}, {}


class Decoder:
    def __init__(self, apps, servers, cfg=None, rule=hybod, static_rank=None, replace_all=False):
        """
        cfg: ResourceConfig (default: the basic model); rule: priority rule of the conflict set;
        static_rank: {a: {n: rank}} used instead of the rank under X (ablation);
        replace_all: recompute every ready task after each booking (slow reference, used by the tests).
        """
        self.apps, self.servers = apps, servers
        self.cfg = cfg if cfg is not None else ResourceConfig()
        self.rule, self.static_rank, self.replace_all = rule, static_rank, replace_all
        self.has_output = self.cfg.output_ratio > 0.0
        self.deadline, self.succ, self.preds = {}, {}, {}
        self.dur, self.energy, self.cost = {}, {}, {}        # (a, n, m) -> (t_tx, t_comp), J, cost
        self.t_dl, self.e_rx, self.t_bb = {}, {}, {}         # download time and energy, backbone transfer time
        for a, app in enumerate(apps, start=1):
            self.deadline[a], self.succ[a] = app.deadline, app.successors()
            for n, task in enumerate(app.tasks, start=1):
                self.preds[(a, n)] = list(app.deps.get(n, []))
                output = self.cfg.output_ratio * task.size
                self.t_bb[(a, n)] = output / self.cfg.backbone_rate
                for m in task.feasible:
                    key = (a, n, m)
                    t_tx, t_comp = self.dur[key] = task_durations(app, n, m, servers)
                    if m == 0:
                        self.energy[key], self.cost[key] = local_energy(app.kappa, task.load, app.f_dev), 0.0
                        self.t_dl[key] = self.e_rx[key] = 0.0
                    else:
                        self.energy[key] = TX_POWER_W * t_tx
                        self.cost[key] = servers[m].price[task.service] * task.load
                        self.t_dl[key] = output / downlink_rate(app, task, servers[m], self.cfg)
                        self.e_rx[key] = self.cfg.rx_power * self.t_dl[key]

    # ----- quantities that depend on X only ---------------------------------------------------------------------
    def downloads(self, X):
        """Edge tasks whose output must reach the device: a successor runs locally, or the task is an exit task."""
        if not self.has_output:
            return set()
        return {(a, n) for a, succ in self.succ.items() for n, following in succ.items()
                if X[a][n] > 0 and (not following or any(X[a][k] == 0 for k in following))}

    def ranks(self, X, downloads):
        """(rank, P_succ) under X: task weight = signalling + upload + computation; DAG edges add the download or
        backbone transfer they need. P_succ is the part of the longest path after the task."""
        rank, after = {}, {}
        if self.static_rank is not None:
            for a, succ in self.succ.items():
                for n, following in succ.items():
                    rank[(a, n)] = self.static_rank[a][n]
                    after[(a, n)] = max((self.static_rank[a][k] for k in following), default=0.0)
            return rank, after
        delta = self.cfg.delta

        def transfer(a, n, k):
            m, mk = X[a][n], X[a][k]
            if not self.has_output or m == 0 or m == mk:
                return 0.0
            if mk == 0:
                return self.t_dl[(a, n, m)]
            return max(0.0, self.t_bb[(a, n)] - (delta + self.dur[(a, k, mk)][0]))   # overlaps the upload of k

        def visit(a, n):
            if (a, n) not in rank:
                m, following = X[a][n], self.succ[a][n]
                if following:
                    tail = max(transfer(a, n, k) + visit(a, k) for k in following)
                else:
                    tail = self.t_dl[(a, n, m)] if (a, n) in downloads else 0.0
                weight = sum(self.dur[(a, n, m)])
                after[(a, n)] = tail
                rank[(a, n)] = (weight + delta if m > 0 else weight) + tail
            return rank[(a, n)]

        for a, succ in self.succ.items():
            for n in succ:
                visit(a, n)
        return rank, after

    # ----- one task -----------------------------------------------------------------------------------------------
    def _place(self, t, X, st):
        """Earliest timing of task t = (a, n) on its processor under the current state (nothing is booked)."""
        a, n = t
        m, preds, finish = X[a][n], self.preds[t], st.finish
        t_tx, t_comp = self.dur[(a, n, m)]
        if m == 0:
            ready = max((st.dl_finish.get((a, p), finish[(a, p)]) for p in preds), default=0.0)
            start = max(st.device.get(a, 0.0), ready)
            return _Placement(start, start + t_comp, ("device", a), ready)
        request = max((finish[(a, p)] for p in preds), default=0.0) + self.cfg.delta
        request = tx_start = max(st.radio.get(a, 0.0), request)
        channel = None
        if st.channels is not None:
            channel, tx_start = _pick(st.channels, request)
        tx_finish = ready = tx_start + t_tx
        for p in preds:
            mp = X[a][p]
            if mp == m:
                ready = max(ready, finish[(a, p)])
            elif mp > 0 and self.has_output:
                ready = max(ready, finish[(a, p)] + self.t_bb[(a, p)])
        core, start = _pick(st.cores[m], ready)
        return _Placement(start, start + t_comp, ("server", m, core), ready, tx_start, tx_finish, channel, request)

    def _book(self, t, pl, X, st, download):
        a, n = t
        if pl.tx_start is None:
            st.device[a] = pl.finish
        else:
            st.radio[a] = pl.tx_finish
            if pl.channel is not None:
                st.channels[pl.channel] = pl.tx_finish
            st.cores[pl.processor[1]][pl.processor[2]] = pl.finish
        st.finish[t] = pl.finish
        if download:
            st.dl_start[t] = max(st.downlink.get(a, 0.0), pl.finish)
            st.dl_finish[t] = st.downlink[a] = st.dl_start[t] + self.t_dl[(a, n, X[a][n])]

    # ----- schedules ------------------------------------------------------------------------------------------------
    def schedule(self, X, full=False):
        """Schedule of profile X with the dispatching rule of the decoder; full=True also returns all timings."""
        downloads = self.downloads(X)
        rank, after = self.ranks(X, downloads)
        missing = {t: len(p) for t, p in self.preds.items()}
        st, timings = _State(self), {}
        placed = {t: self._place(t, X, st) for t, k in missing.items() if k == 0}        # the ready tasks
        while placed:
            first = min(placed, key=lambda t: (placed[t].finish, t))
            c_star, processor = placed[first].finish, placed[first].processor
            conflict = [t for t, p in placed.items() if p.processor == processor and p.start < c_star] or [first]

            def priority(t):
                dl = self.deadline[t[0]]
                slack = dl - (placed[t].finish + after[t])
                return (self.rule(slack, rank[t], dl), -rank[t], t)

            best = min(conflict, key=priority)
            pl = placed.pop(best)
            self._book(best, pl, X, st, best in downloads)
            if full:
                timings[best] = self._timing(best, pl, X, st)
            for t, q in placed.items():
                if self.replace_all or self._affected(t, q, best, pl, st):
                    placed[t] = self._place(t, X, st)
            a, n = best
            for k in self.succ[a][n]:
                missing[(a, k)] -= 1
                if missing[(a, k)] == 0:
                    placed[(a, k)] = self._place((a, k), X, st)
        return self._result(X, st, downloads, timings)

    @staticmethod
    def _affected(t, q, best, pl, st):
        """Can booking `best` (placement pl) change the placement q of the ready task t?"""
        if q.processor == pl.processor:
            return True
        if pl.tx_start is None or q.tx_start is None:
            return False
        if q.processor[1] == pl.processor[1] or t[0] == best[0]:                # same server, or same device radio
            return True
        return pl.channel is not None and (q.channel == pl.channel or q.tx_request >= st.channels[pl.channel])

    def schedule_order(self, X, order, full=False):
        """List schedule: the tasks are booked in the given precedence-feasible order."""
        downloads = self.downloads(X)
        st, timings = _State(self), {}
        for t in order:
            pl = self._place(t, X, st)
            self._book(t, pl, X, st, t in downloads)
            if full:
                timings[t] = self._timing(t, pl, X, st)
        return self._result(X, st, downloads, timings)

    @staticmethod
    def _timing(t, pl, X, st):
        return dict(proc=X[t[0]][t[1]], start=pl.start, finish=pl.finish, ready=pl.ready, tx_start=pl.tx_start,
                    tx_finish=pl.tx_finish, channel=pl.channel,
                    core=pl.processor[2] if pl.tx_start is not None else None,
                    dl_start=st.dl_start.get(t), dl_finish=st.dl_finish.get(t))

    def _result(self, X, st, downloads, timings):
        energy = cost = 0.0
        completion = {}
        for a, succ in self.succ.items():
            ends = []
            for n in succ:
                key = (a, n, X[a][n])
                energy += self.energy[key]
                if (a, n) in downloads:
                    energy += self.e_rx[key]
                cost += self.cost[key]
                ends.append(st.dl_finish.get((a, n), math.inf) if not succ[n] and (a, n) in downloads
                            else st.finish[(a, n)])
            completion[a] = max(ends)
        return Schedule(energy, cost, max(completion.values()), completion, timings)

    # ----- HEFT placement -----------------------------------------------------------------------------------------
    def heft_profile(self):
        """Profile of the HEFT heuristic: tasks by descending HEFT rank, each on the processor with the earliest finish
        time under the current resource state. The output of an edge task is downloaded when its first local
        successor is placed."""
        X = {a: {} for a in self.succ}
        st = _State(self)
        for t in order_global(rank_heft(self.apps, self.servers)):
            a, n = t
            best = None
            for m in self.apps[a - 1].tasks[n - 1].feasible:
                X[a][n] = m
                added, busy = {}, st.downlink.get(a, 0.0)
                if m == 0 and self.has_output:
                    for p in self.preds[t]:
                        if X[a][p] > 0 and (a, p) not in st.dl_finish:
                            busy = max(busy, st.finish[(a, p)]) + self.t_dl[(a, p, X[a][p])]
                            added[(a, p)] = busy
                st.dl_finish.update(added)
                pl = self._place(t, X, st)
                for p in added:
                    del st.dl_finish[p]
                if best is None or pl.finish < best[1].finish - 1e-15:
                    best = (m, pl, added, busy)
            m, pl, added, busy = best
            X[a][n] = m
            st.dl_finish.update(added)
            if added:
                st.downlink[a] = busy
            self._book(t, pl, X, st, download=False)
        return X
