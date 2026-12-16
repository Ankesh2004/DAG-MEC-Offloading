import random

import pytest

from dagmec.checker import check_schedule
from dagmec.environment import build_instance, cp_min, serial_bound
from dagmec.literature import LITERATURE, LiteratureScheduler, urgency
from dagmec.resources import ResourceConfig
from dagmec.scheduling import (Decoder, earliest_deadline_first, hybod, least_slack_first, order_global,
                               order_sequential, rank_heft, rank_local)
from dagmec.workflows import N_TASKS, WORKFLOWS

CONFIGS = [ResourceConfig(), ResourceConfig(cores=2), ResourceConfig(cores=4, channels=2), ResourceConfig(channels=3),
           ResourceConfig(output_ratio=0.5), ResourceConfig(delta=0.01),
           ResourceConfig(cores=2, channels=4, output_ratio=1.0, delta=0.005),
           ResourceConfig(cores=2, channels=6, output_ratio=0.1, delta=0.001)]


def random_profile(apps, rng):
    return {a: {n: rng.choice(t.feasible) for n, t in enumerate(app.tasks, 1)} for a, app in enumerate(apps, 1)}


@pytest.mark.parametrize("cfg", CONFIGS)
@pytest.mark.parametrize("size", [(4, 10, 6), (4, 20, 6), (2, 6, 8)])
def test_schedules_are_valid(cfg, size):
    rng = random.Random(1)
    for seed in range(3):
        apps, servers = build_instance(*size, seed)
        decoders = [Decoder(apps, servers, cfg, rule) for rule in (hybod, least_slack_first, earliest_deadline_first)]
        orders = [order_global(rank_heft(apps, servers)), order_sequential(apps, rank_local(apps, servers))]
        for _ in range(3):
            X = random_profile(apps, rng)
            schedules = [d.schedule(X, full=True) for d in decoders]
            schedules += [decoders[0].schedule_order(X, o, full=True) for o in orders]
            schedules += [LiteratureScheduler(decoders[0], name).schedule(X, full=True) for name in LITERATURE]
            for s in schedules:
                assert check_schedule(apps, servers, cfg, X, s) == []
                for a, app in enumerate(apps, 1):
                    assert s.completion[a] >= max(cp_min(app, servers), serial_bound(app, servers)) - 1e-12


def test_checker_finds_errors():
    apps, servers = build_instance(4, 10, 6, 0)
    X = random_profile(apps, random.Random(0))
    s = Decoder(apps, servers, CONFIGS[-1]).schedule(X, full=True)
    s.tasks[(1, 1)]["start"] += 0.01
    s.energy *= 1.01
    assert len(check_schedule(apps, servers, CONFIGS[-1], X, s)) >= 2


@pytest.mark.parametrize("cfg", CONFIGS)
def test_incremental_update_is_exact(cfg):
    """Recomputing only the affected ready tasks gives the same schedule as recomputing all of them."""
    rng = random.Random(2)
    for seed in range(4):
        apps, servers = build_instance(4, 20, 6, seed)
        fast, full = Decoder(apps, servers, cfg), Decoder(apps, servers, cfg, replace_all=True)
        for _ in range(5):
            X = random_profile(apps, rng)
            assert fast.schedule(X, full=True) == full.schedule(X, full=True)


def test_hybod_classes():
    at_risk, safe, hopeless = hybod(0.1, 1.0, 1.0), hybod(0.2, 1.0, 1.0), hybod(-0.1, 1.0, 1.0)
    assert at_risk < safe < hopeless
    assert hybod(0.05, 1.0, 1.0) < at_risk                      # least slack first
    assert hybod(0.5, 2.0, 1.0) < safe                          # largest rank first


def test_heft_profile_is_feasible():
    for cfg in CONFIGS:
        apps, servers = build_instance(4, 10, 6, 3)
        d = Decoder(apps, servers, cfg)
        X = d.heft_profile()
        assert all(X[a][n] in t.feasible for a, app in enumerate(apps, 1) for n, t in enumerate(app.tasks, 1))
        assert check_schedule(apps, servers, cfg, X, d.schedule(X, full=True)) == []


def test_uls_urgency():
    """Chain 1 -> 2 with weights 1 and 3 and deadline 8: top levels 0, 1 and sub-deadlines 2, 8."""
    assert urgency({1: [2], 2: []}, {1: [], 2: [1]}, {1: 1.0, 2: 3.0}, 8.0) == {1: 1.0, 2: 4.5}


def test_instances_are_reproducible_and_paired():
    tight, again, loose = (build_instance(4, 10, 6, 7, regime=r) for r in ("tight", "tight", "loose"))
    assert tight == again
    assert [a.tasks for a in tight[0]] == [a.tasks for a in loose[0]] and tight[1] == loose[1]
    for app in tight[0]:
        assert 1.5 <= app.deadline / cp_min(app, tight[1]) <= 3.0


@pytest.mark.parametrize("name", WORKFLOWS)
def test_workflows(name):
    deps = WORKFLOWS[name]()
    assert len(deps) == N_TASKS and all(p < n for n, preds in deps.items() for p in preds)
    apps, servers = build_instance(4, 3, N_TASKS, 0, workflow=name)
    X = random_profile(apps, random.Random(0))
    assert check_schedule(apps, servers, CONFIGS[-1], X, Decoder(apps, servers, CONFIGS[-1]).schedule(X, full=True)) == []
