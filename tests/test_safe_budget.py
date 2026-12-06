"""Budgeted MCIE-Safe (modification only) against exhaustive enumeration."""

from __future__ import annotations

import itertools
import random
from fractions import Fraction

import numpy as np

from mcie.model import Region, SituationTable, classify_degree, degree_from_integer_state
from mcie.solvers.safe_budget import SafeBudgetModel

BETA, ALPHA = Fraction(1, 4), Fraction(3, 4)


def region(R, w, i, j):
    n2 = int(np.dot(w, np.abs(R[i].astype(int) - R[j].astype(int))))
    return classify_degree(degree_from_integer_state(n2, int(w.sum())), BETA, ALPHA)


def enumerate_plans(R, w, ia, ib, target):
    n, m = R.shape
    base = {(i, j): region(R, w, i, j) for i, j in itertools.combinations(range(n), 2)}
    opts = []
    for t in range(m):
        o = [None] + [(src, r) for src in (ia, ib) for r in (-1, 0, 1) if r != R[src, t]]
        opts.append(o)
    out = []
    for choice in itertools.product(*opts):
        C = R.copy()
        for t, act in enumerate(choice):
            if act is not None:
                C[act[0], t] = act[1]
        if region(C, w, ia, ib) != target:
            continue
        changes = sum(1 for p, reg in base.items() if p != (ia, ib) and region(C, w, *p) != reg)
        out.append((sum(a is not None for a in choice), changes))
    return out


def test_budgeted_safe_matches_enumeration():
    rng = random.Random(7)
    checked = 0
    while checked < 30:
        n, m = rng.randint(4, 5), 3
        R = np.array([[rng.choice((-1, 0, 1)) for _ in range(m)] for _ in range(n)], dtype=np.int8)
        w = np.array([rng.choice((1, 1, 2)) for _ in range(m)], dtype=np.int64)
        R[1] = -R[0]
        if region(R, w, 0, 1) != Region.CR:
            continue
        st = SituationTable("t", R, np.ones_like(R, dtype=bool), tuple(f"a{i}" for i in range(n)),
                            tuple(f"i{t}" for t in range(m)), weights=w)
        for target in (Region.AR, Region.NR):
            plans = enumerate_plans(R, w, 0, 1, target)
            model = SafeBudgetModel(st, "a0", "a1", BETA, ALPHA, target)
            hard = model.solve("cost", h=0)
            feas0 = [c for c, ch in plans if ch == 0]
            if feas0:
                assert hard["status"] == "OPTIMAL" and hard["cost"] == min(feas0) and hard["bystander_changes"] == 0
            else:
                assert hard["status"] == "INFEASIBLE"
            if not plans:
                assert model.solve("changes")["status"] == "INFEASIBLE"
                continue
            hmin = min(ch for _, ch in plans)
            r = model.solve("changes")
            assert r["status"] == "OPTIMAL" and r["objective"] == hmin == r["bystander_changes"]
            r2 = model.solve("cost", h=hmin)
            assert r2["cost"] == min(c for c, ch in plans if ch <= hmin) and r2["bystander_changes"] <= hmin
            cloc = min(c for c, _ in plans)
            hdag = min(ch for c, ch in plans if c <= cloc)
            r3 = model.solve("changes", cost_cap=cloc)
            assert r3["objective"] == hdag and r3["cost"] <= cloc
        checked += 1
