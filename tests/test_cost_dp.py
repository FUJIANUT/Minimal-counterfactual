"""Cost-DP and Cost-FPTAS (Theorem 11) against brute force and the ILP."""

from __future__ import annotations

import itertools
import random
from fractions import Fraction

import numpy as np

from mcie.model import PairInstance, Region
from mcie.solvers import SolveStatus, solve_cost_dp, solve_cost_fptas, solve_pair_ilp
from mcie.solvers.common import build_pair_options, evaluate_pair_selection

BETA, ALPHA = Fraction(1, 4), Fraction(3, 4)


def mkpair(a, b, w):
    m = len(a)
    return PairInstance("a", "b", tuple(f"i{i}" for i in range(m)), np.array(a, dtype=np.int8),
                        np.array(b, dtype=np.int8), np.array(w, dtype=np.int64), np.arange(m))


def random_cr_pair(rng, m):
    while True:
        a = [rng.choice((-1, 0, 1)) for _ in range(m)]
        b = [-x if rng.random() < 0.8 else rng.choice((-1, 0, 1)) for x in a]
        w = [rng.randint(1, 5) for _ in range(m)]
        p = mkpair(a, b, w)
        if p.exact_degree() >= ALPHA:
            return p


def brute_force_min_cost(pair, operators, issue_costs):
    menus, _ = build_pair_options(pair, operators=operators, full_mod_menu=True, issue_costs=issue_costs)
    best = None
    for sel in itertools.product(*[range(len(menu)) for menu in menus]):
        ev = evaluate_pair_selection(menus, sel, beta=BETA, alpha=ALPHA)
        if ev["valid"] and ev["region"] == Region.AR and (best is None or ev["cost"] < best):
            best = ev["cost"]
    return best


def test_cost_dp_matches_brute_force_small():
    rng = random.Random(7)
    checked = 0
    for _ in range(120):
        m = rng.randint(2, 6)
        p = random_cr_pair(rng, m)
        ops = rng.choice([("mod",), ("del",), ("mod", "del"), ("mod", "rew")])
        costs = [rng.randint(1, 5) for _ in range(m)]
        bf = brute_force_min_cost(p, ops, costs)
        res = solve_cost_dp(p, beta=BETA, alpha=ALPHA, operators=ops, issue_costs=costs)
        if bf is None:
            assert res.status == SolveStatus.INFEASIBLE
        else:
            assert res.status == SolveStatus.OPTIMAL
            assert res.objective_value == bf
            assert res.post_region == Region.AR
            checked += 1
    assert checked >= 60


def test_cost_dp_matches_ilp_medium():
    rng = random.Random(11)
    for _ in range(25):
        m = rng.randint(15, 40)
        p = random_cr_pair(rng, m)
        costs = [rng.randint(1, 5) for _ in range(m)]
        dp = solve_cost_dp(p, beta=BETA, alpha=ALPHA, operators=("mod", "del"), issue_costs=costs)
        ilp = solve_pair_ilp(p, target="AR", beta=BETA, alpha=ALPHA, operators=("mod", "del"), issue_costs=costs)
        assert dp.status == ilp.status == SolveStatus.OPTIMAL
        assert dp.objective_value == ilp.objective_value


def test_fptas_within_one_plus_eps():
    rng = random.Random(5)
    for eps in (Fraction(1, 2), Fraction(1, 10)):
        for use_lp in (True, False):
            for _ in range(20):
                m = rng.randint(3, 25)
                p = random_cr_pair(rng, m)
                costs = [rng.randint(1, 9) for _ in range(m)]
                exact = solve_cost_dp(p, beta=BETA, alpha=ALPHA, operators=("mod", "del"), issue_costs=costs)
                approx = solve_cost_fptas(p, beta=BETA, alpha=ALPHA, eps=eps, operators=("mod", "del"),
                                          issue_costs=costs, use_lp_bound=use_lp)
                assert exact.status == SolveStatus.OPTIMAL
                assert approx.status in (SolveStatus.OPTIMAL, SolveStatus.APPROX_FEASIBLE)
                if approx.status == SolveStatus.OPTIMAL:
                    assert approx.objective_value == exact.objective_value
                assert approx.post_region == Region.AR
                assert exact.objective_value <= approx.objective_value <= (1 + eps) * exact.objective_value


def test_retention_blocks_cheap_all_deletion():
    # every issue fully opposed; deleting everything is cheapest but empties the agenda
    p = mkpair([1, 1, 1], [-1, -1, -1], [1, 1, 1])
    res = solve_cost_dp(p, beta=BETA, alpha=ALPHA, operators=("del",), issue_costs=[1, 1, 1])
    assert res.status == SolveStatus.INFEASIBLE  # deletion alone cannot leave a retained bad issue in AR
    res2 = solve_cost_dp(p, beta=BETA, alpha=ALPHA, operators=("mod", "del"), issue_costs=[1, 1, 1])
    assert res2.status == SolveStatus.OPTIMAL and res2.post_region == Region.AR
    assert any(a.kind == "mod" for a in res2.plan)


def test_invalid_source_reported():
    p = mkpair([1, 1, 1, 1], [1, 1, 1, -1], [1, 1, 1, 1])  # degree 1/4, not in CR
    assert solve_cost_dp(p, beta=BETA, alpha=ALPHA).status == SolveStatus.INVALID_SOURCE
    assert solve_cost_fptas(p, beta=BETA, alpha=ALPHA, eps=Fraction(1, 2)).status == SolveStatus.INVALID_SOURCE
