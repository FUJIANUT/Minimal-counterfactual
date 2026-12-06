"""Finite-level reweighting (half weight) across the pair-level solvers."""

from __future__ import annotations

import itertools
import random
from fractions import Fraction

import numpy as np

from mcie.model import PairInstance, Region
from mcie.solvers import (SolveStatus, solve_cost_dp, solve_greedy_flip, solve_grid_dp,
                          solve_pair_ilp)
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
        p = mkpair(a, b, [rng.randint(1, 5) for _ in range(m)])
        if p.exact_degree() >= ALPHA:
            return p


def brute(pair, ops, target):
    menus, _ = build_pair_options(pair, operators=ops, full_mod_menu=True)
    best = None
    for sel in itertools.product(*[range(len(menu)) for menu in menus]):
        ev = evaluate_pair_selection(menus, sel, beta=BETA, alpha=ALPHA)
        if ev["valid"] and ev["region"] == target and (best is None or ev["touched"] < best):
            best = ev["touched"]
    return best


def test_default_menus_unchanged_without_rew_half():
    p = mkpair([1, 0, -1], [-1, 1, -1], [3, 1, 2])
    menus, iw = build_pair_options(p, operators=("mod", "del"))
    assert list(iw) == [3, 1, 2]
    assert all(o.action_id != "rew_half" for menu in menus for o in menu)


def test_rew_half_degree_is_scale_free():
    p = mkpair([1, 1], [-1, 1], [1, 1])  # degree 1/2
    menus, iw = build_pair_options(p, operators=("rew_half",))
    assert list(iw) == [2, 2]
    ev = evaluate_pair_selection(menus, [0, 0], beta=BETA, alpha=ALPHA)
    assert ev["degree"] == Fraction(1, 2)
    half = [o.action_id for o in menus[0]].index("rew_half")
    ev = evaluate_pair_selection(menus, [half, 0], beta=BETA, alpha=ALPHA)
    assert ev["degree"] == Fraction(1, 3)  # (1*1)/(1+2) after halving the opposed issue


def test_solvers_match_brute_force_with_rew_half():
    rng = random.Random(3)
    for _ in range(80):
        p = random_cr_pair(rng, rng.randint(2, 5))
        for ops in [("rew_half",), ("mod", "rew_half"), ("del", "rew_half")]:
            bf_nr = brute(p, ops, Region.NR)
            nr = solve_grid_dp(p, beta=BETA, alpha=ALPHA, operators=ops)
            ilp_nr = solve_pair_ilp(p, target="NR", beta=BETA, alpha=ALPHA, operators=ops)
            if bf_nr is None:
                assert nr.status == SolveStatus.INFEASIBLE and ilp_nr.status == SolveStatus.INFEASIBLE
            else:
                assert int(nr.objective_value) == bf_nr == int(ilp_nr.objective_value)
            bf_ar = brute(p, ops, Region.AR)
            ar = solve_greedy_flip(p, beta=BETA, alpha=ALPHA, operators=ops)
            cd = solve_cost_dp(p, beta=BETA, alpha=ALPHA, operators=ops)
            if bf_ar is None:
                assert ar.status == SolveStatus.INFEASIBLE and cd.status == SolveStatus.INFEASIBLE
            else:
                assert int(ar.objective_value) == bf_ar == int(cd.objective_value)
