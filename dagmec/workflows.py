"""
DAG structures of four scientific workflows (Bharathi et al., "Characterization of scientific workflows", WORKS 2008)
with 20 tasks each. Only the structure is used; workloads, data sizes and service types come from the instance
generator. Tasks are numbered 1..N in topological order; the result maps each task to its predecessors.
"""
N_TASKS = 20


class _Dag:
    def __init__(self):
        self.deps = {}

    def add(self, preds=()):
        n = len(self.deps) + 1
        self.deps[n] = sorted(preds)
        return n


def montage(k=5):
    d = _Dag()
    project = [d.add() for _ in range(k)]
    diff = [d.add([project[i], project[i + 1]]) for i in range(k - 1)]
    concat = d.add(diff)
    model = d.add([concat])
    background = [d.add([model, project[i]]) for i in range(k)]
    table = d.add(background)
    add = d.add([table])
    shrink = d.add([add])
    d.add([shrink])
    return d.deps


def cybershake(k=8):
    d = _Dag()
    extract = [d.add(), d.add()]
    synthesis = [d.add([extract[i % 2]]) for i in range(k)]
    peak = [d.add([s]) for s in synthesis]
    d.add(synthesis)
    d.add(peak)
    return d.deps


def epigenomics(lanes=4):
    d = _Dag()
    split = d.add()
    ends = []
    for _ in range(lanes):
        x = d.add([split])
        for _ in range(3):
            x = d.add([x])
        ends.append(x)
    merge = d.add(ends)
    index = d.add([merge])
    d.add([index])
    return d.deps


def ligo(k=4, groups=2):
    d = _Dag()
    bank = [d.add() for _ in range(k)]
    inspiral = [d.add([t]) for t in bank]
    thinca = [d.add(inspiral[i::groups]) for i in range(groups)]
    trigger = [d.add([thinca[i % groups]]) for i in range(k)]
    inspiral2 = [d.add([t]) for t in trigger]
    for i in range(groups):
        d.add(inspiral2[i::groups])
    return d.deps


WORKFLOWS = {"montage": montage, "cybershake": cybershake, "epigenomics": epigenomics, "ligo": ligo}


def apply_workflow(apps, name):
    deps = WORKFLOWS[name]()
    for app in apps:
        if len(app.tasks) != len(deps):
            raise ValueError(f"{name} needs {len(deps)} tasks per application, got {len(app.tasks)}")
        app.deps = {n: list(p) for n, p in deps.items()}
