import numpy as np
import pytest

from dagmec.baselines import OPTIMIZERS, heuristic_profiles, make_optimizer
from dagmec.dsma import DSMA, ProblemInfo, Surrogate, seed_profiles
from dagmec.environment import build_instance
from dagmec.metrics import front_quality, holm, jain, nondominated
from dagmec.problem import OffloadingProblem, optimize
from dagmec.resources import ResourceConfig
from dagmec.scheduling import Decoder
from experiments import runner

CENTRE = ResourceConfig(cores=2, channels=6, output_ratio=0.1, delta=0.001)


def make_problem(seed=0, cfg=CENTRE, apps=10):
    return OffloadingProblem(Decoder(*build_instance(4, apps, 6, seed), cfg))


def test_encoding_round_trip():
    enc = make_problem().enc
    g = enc.random(np.random.RandomState(0))
    assert np.array_equal(enc.encode(enc.decode(g)), g)


@pytest.mark.parametrize("cfg", [ResourceConfig(), CENTRE, ResourceConfig(channels=2, output_ratio=1.0)])
def test_surrogate(cfg):
    """E and C are exact and T_hat is a lower bound on the makespan."""
    problem = make_problem(1, cfg)
    G = np.array([problem.enc.random(np.random.RandomState(i)) for i in range(50)])
    for g, (E, C, T) in zip(G, Surrogate(ProblemInfo(problem))(G)):
        s, _ = problem.decode(g)
        assert s.energy == pytest.approx(E, rel=1e-12) and s.cost == pytest.approx(C, rel=1e-12)
        assert T <= s.makespan + 1e-12


def test_seeded_profiles():
    problem = make_problem(2)
    G = seed_profiles(ProblemInfo(problem), 10)
    assert G.shape == (10, problem.n_var) and np.all(G >= 0) and np.all(G <= problem.xu)
    assert problem.decode(G[0])[0].cost == 0.0                          # all-local
    assert problem.decode(G[1])[0].energy == min(problem.decode(g)[0].energy for g in G)


@pytest.mark.parametrize("method", OPTIMIZERS)
def test_optimizers_are_reproducible(method):
    archives = []
    for _ in range(2):
        problem = make_problem(3)
        optimize(problem, make_optimizer(method, problem, 3), seed=3, budget=1000)
        assert problem.n_decodes >= 1000
        archives.append(problem.archive)
    assert archives[0] == archives[1]


@pytest.mark.parametrize("switch", [dict(seeding=False), dict(prescreening=False), dict(local_search=False),
                                    dict(adaptive=False), dict(half_mutation=True)])
def test_ablation_switches(switch):
    problem = make_problem(4)
    optimize(problem, DSMA(problem, 4, **switch), seed=4, budget=600)
    assert problem.n_decodes >= 600


def test_front_is_feasible_and_nondominated():
    problem = make_problem(5)
    optimize(problem, make_optimizer("DSMA", problem, 5), seed=5, budget=1500)
    F, genes = problem.front()
    assert len(F) > 0 and len(nondominated(F)) == len(F)
    for p, g in zip(F, genes):
        s, v = problem.decode(g)
        assert v == 0 and (s.energy, s.cost, s.makespan) == tuple(p)


def test_heuristics():
    assert set(heuristic_profiles(make_problem(6))) == {"HEFT", "min-energy", "all-local", "fastest", "deadline-aware"}


def test_metrics():
    q = front_quality({"best": [[0, 0, 0]], "worst": [[1, 1, 1]], "none": []})
    assert q["best"] == pytest.approx((1.1 ** 3, 0.0))
    assert q["worst"] == pytest.approx((0.1 ** 3, 3 ** 0.5))
    assert q["none"][0] == 0.0 and np.isnan(q["none"][1])
    assert jain([1, 1, 1]) == pytest.approx(1.0) and jain([1, 0]) == pytest.approx(0.5)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def _square(job):
    return dict(y=job["x"] ** 2)


def test_runner_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    monkeypatch.setenv("WORKERS", "1")
    runner.run("demo", [dict(x=1), dict(x=2)], _square)
    with open(tmp_path / "demo.jsonl", "a") as f:
        f.write('{"job": {"x": 3}, "y"')                                # an interrupted write
    runner.run("demo", [dict(x=x) for x in (1, 2, 3)], _square)
    assert sorted(r["y"] for r in runner.load("demo")) == [1, 4, 9]
