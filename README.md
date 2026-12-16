# DAG-aware multi-objective task offloading for heterogeneous MEC

Code of the paper *Multi-Objective Task Offloading for Heterogeneous MEC Systems: A DAG-Aware Framework for
Deadline-Constrained Applications*.

Several applications, each a DAG of tasks with a deadline, share a set of edge servers that offer different service
types. Every task runs on its device or on a server that offers its service. The goal is to minimize device energy,
edge computation cost and makespan while meeting every deadline. The package contains

- the **system model** with multi-core servers, a limited pool of uplink sub-channels, transfer of task outputs and
  signalling delay;
- **hybod**, a dispatching rule that turns an offloading profile into a schedule;
- **DSMA**, a memetic multi-objective algorithm that searches the offloading profiles;
- the compared methods: LSF, EDF, HEFT, sequential scheduling, Rank_Hybd and ULS as schedulers; NSGA-II and NSGA-III as
  optimizers; five placement heuristics;
- all experiments and figures of the evaluation, with the instance generator and the seeds.

## Installation

Python 3.11:

```
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                # about one minute
```

Keep the pinned pymoo version: other versions draw random numbers in a different order, so the same seed gives another
run. The published ablation table was computed with pymoo 0.6.2 and is reproduced exactly with that version; all other
results use the pinned 0.6.1.3.

## Example

```python
from dagmec.baselines import make_optimizer
from dagmec.environment import build_instance
from dagmec.problem import OffloadingProblem, optimize
from dagmec.resources import ResourceConfig
from dagmec.scheduling import Decoder

apps, servers = build_instance(n_servers=4, n_apps=10, n_tasks=6, seed=1)
decoder = Decoder(apps, servers, ResourceConfig(cores=2, channels=6, output_ratio=0.1, delta=0.001))   # hybod

problem = OffloadingProblem(decoder)
optimize(problem, make_optimizer("DSMA", problem, seed=1), seed=1, budget=2000)
front, genes = problem.front()                              # rows: energy (J), cost, makespan (s)

X = problem.enc.decode(genes[0])                            # {application: {task: processor}}, 0 = device
schedule = decoder.schedule(X, full=True)                   # start and finish times in schedule.tasks
```

## Structure

| Module | Content |
|---|---|
| `dagmec/equations.py` | computation, transmission, energy |
| `dagmec/environment.py` | instance generator, deadlines, lower bounds on the completion time |
| `dagmec/workflows.py` | Montage, CyberShake, Epigenomics and LIGO structures |
| `dagmec/resources.py` | parameters of the shared resources |
| `dagmec/scheduling.py` | decoder, hybod, LSF, EDF, HEFT, sequential order |
| `dagmec/literature.py` | Rank_Hybd and ULS |
| `dagmec/problem.py` | chromosome, deadline constraint, decode budget, feasible front |
| `dagmec/operators.py` | crossover and mutation |
| `dagmec/dsma.py` | DSMA: seeding, pre-screening, local search, adaptation |
| `dagmec/baselines.py` | NSGA-II, NSGA-III, placement heuristics |
| `dagmec/metrics.py` | hypervolume, IGD+, deadline satisfaction, fairness, statistical tests |
| `dagmec/checker.py` | independent check of a schedule against the model |
| `experiments/` | experiments and figures (`scenarios.py` holds all scenarios and seeds) |
| `tests/` | tests |

## Experiments

Run every command from this folder. `run` computes, `analyze` prints the tables and tests.

| Experiment | Commands (`python -m experiments. ...`) | CPU time |
|---|---|---|
| Deadline satisfaction of the dispatching rules | `dispatching run`, `dispatching analyze` | short |
| DSMA, NSGA-II, NSGA-III: 16 scenarios and two further ones | `optimizers run scenarios`, `optimizers analyze scenarios` | 33 h |
| Scientific workflows | `optimizers run workflows`, `optimizers analyze workflows` | 6 h |
| 60 and 100 applications | `optimizers run large`, `optimizers analyze large` | 13 h |
| Convergence | `convergence run`, `convergence analyze` | 2 h |
| Ablation | `ablation run`, `ablation analyze` | 14 h |
| Published schedulers, fixed profiles | `literature run schedule`, `literature analyze schedule` | short |
| Published schedulers inside NSGA-II | `literature run optimize`, `literature analyze optimize` | 8 h |
| Run time of the decoder | `decode_time` | short |

The CPU times are sums over all runs on a laptop; divide them by the number of processes. `WORKERS` sets that number
(default: all CPUs but one), `RESULTS_DIR` the output folder (default: `results/`). An interrupted experiment continues
where it stopped when the same command is started again. A part of an experiment can be selected, for example
`python -m experiments.optimizers run scenarios centre A40`.

Figures, once the experiments they need are finished:

```
python -m experiments.figures data          # results -> results/figures/<name>.txt
python -m experiments.figures plot          # <name>.txt -> <name>.pdf and <name>.png
python -m experiments.figures all hypervolume igd
```

The figures are `locations`, `dispatching`, `hypervolume`, `fronts`, `convergence` and `igd`. `plot` reads only the text
file.
