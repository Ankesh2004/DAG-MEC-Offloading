"""
Independent check of a schedule against the system model. It recomputes durations, data arrivals, resource occupancy,
completion times, energy and cost from the model equations and shares no code with the decoder.
"""
from dagmec.equations import TX_POWER_W, distance, local_energy, shannon_rate

EPS = 1e-9


def _peak(intervals):
    """Largest number of intervals that overlap."""
    intervals = [(s, f) for s, f in intervals if f - s > EPS]
    level = peak = 0
    for _, step in sorted([(s, 1) for s, _ in intervals] + [(f, -1) for _, f in intervals]):
        level += step
        peak = max(peak, level)
    return peak


def check_schedule(apps, servers, cfg, X, schedule):
    """List of violated rules (empty if the schedule, computed with full=True, is valid)."""
    problems, busy = [], {}
    energy = cost = 0.0

    def need(ok, text):
        if not ok:
            problems.append(text)

    def close(a, b):
        return abs(a - b) <= EPS

    for a, app in enumerate(apps, start=1):
        succ, ends = app.successors(), []
        for n, task in enumerate(app.tasks, start=1):
            name, r = f"task ({a},{n})", schedule.tasks[(a, n)]
            m, preds = r["proc"], app.deps.get(n, [])
            need(m == X[a][n] and m in task.feasible, f"{name}: wrong processor")

            def arrival(p):
                q = schedule.tasks[(a, p)]
                if q["proc"] in (0, m) or cfg.output_ratio == 0:
                    return q["finish"]
                if m == 0:
                    return q["dl_finish"] if q["dl_finish"] is not None else float("inf")
                return q["finish"] + cfg.output_ratio * app.tasks[p - 1].size / cfg.backbone_rate

            need(all(r["start"] >= arrival(p) - EPS for p in preds), f"{name}: starts before its input arrives")
            end = r["finish"]
            if m == 0:
                need(close(r["finish"] - r["start"], task.load / app.f_dev), f"{name}: wrong computation time")
                energy += local_energy(app.kappa, task.load, app.f_dev)
                busy.setdefault(("device", a), []).append((r["start"], r["finish"]))
            else:
                server = servers[m]
                dist = distance(app.loc, server.loc)
                t_tx = task.size / shannon_rate(dist, task.H)
                need(close(r["finish"] - r["start"], task.load / server.speed[task.service]),
                     f"{name}: wrong computation time")
                need(close(r["tx_finish"] - r["tx_start"], t_tx), f"{name}: wrong upload time")
                need(all(r["tx_start"] >= schedule.tasks[(a, p)]["finish"] + cfg.delta - EPS for p in preds),
                     f"{name}: upload before its predecessors finished")
                need(r["start"] >= r["tx_finish"] - EPS, f"{name}: starts before its upload finished")
                need(0 <= r["core"] < cfg.cores, f"{name}: unknown core")
                energy += TX_POWER_W * t_tx
                cost += server.price[task.service] * task.load
                busy.setdefault(("radio", a), []).append((r["tx_start"], r["tx_finish"]))
                busy.setdefault(("uplink",), []).append((r["tx_start"], r["tx_finish"]))
                busy.setdefault(("core", m, r["core"]), []).append((r["start"], r["finish"]))
                wanted = cfg.output_ratio > 0 and (not succ[n] or any(X[a][k] == 0 for k in succ[n]))
                need(wanted == (r["dl_start"] is not None), f"{name}: missing or unnecessary download")
                if wanted and r["dl_start"] is not None:
                    t_dl = cfg.output_ratio * task.size / shannon_rate(dist, task.H, cfg.dl_bandwidth, cfg.bs_power)
                    need(close(r["dl_finish"] - r["dl_start"], t_dl) and r["dl_start"] >= r["finish"] - EPS,
                         f"{name}: wrong download")
                    energy += cfg.rx_power * t_dl
                    busy.setdefault(("downlink", a), []).append((r["dl_start"], r["dl_finish"]))
                    if not succ[n]:
                        end = r["dl_finish"]
            ends.append(end)
        need(close(max(ends), schedule.completion[a]), f"application {a}: wrong completion time")
    for key, intervals in busy.items():
        capacity = (cfg.channels or len(intervals)) if key == ("uplink",) else 1
        need(_peak(intervals) <= capacity, f"{key}: more than {capacity} operations at once")
    need(abs(energy - schedule.energy) <= EPS * max(1.0, energy), "wrong energy")
    need(abs(cost - schedule.cost) <= EPS * max(1.0, cost), "wrong cost")
    return problems
