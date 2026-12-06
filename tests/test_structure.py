"""Exact support counting, uniqueness, and necessary core against brute force."""

from __future__ import annotations

import itertools
import random
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcie.model import PairInstance  # noqa: E402
import run_structure as RS  # noqa: E402

BETA, ALPHA = Fraction(1, 4), Fraction(3, 4)


def mkpair(a, b, w):
    m = len(a)
    return PairInstance("a", "b", tuple(f"i{i}" for i in range(m)), np.array(a, dtype=np.int8),
                        np.array(b, dtype=np.int8), np.array(w, dtype=np.int64), np.arange(m))


def brute(pair, beta):
    m = len(pair.issue_ids)
    w = [int(x) for x in pair.weights]
    d2 = [int(x) for x in pair.doubled_distances]
    gains = [Fraction(w[t] * d2[t], 2) for t in range(m)]
    theta = sum(gains) - beta * sum(w)
    for k in range(0, m + 1):
        sups = [set(S) for S in itertools.combinations(range(m), k) if sum(gains[t] for t in S) >= theta]
        if sups:
            core = set.intersection(*sups)
            return k, len(sups), len(core)
    return None


def test_k_star_equal_to_agenda_size_is_unique_and_fully_forced():
    # k* = m: the whole agenda is the only minimum support and every issue is forced
    for a, b, w in (([1], [-1], [1]), ([1, 1], [-1, -1], [1, 2]), ([1, 1, 1], [-1, -1, -1], [1, 1, 1])):
        p = mkpair(a, b, w)
        rec = RS.structure(p, BETA, ALPHA)
        k, n_sup, core = brute(p, BETA)
        assert rec["k_star"] == k == len(a)
        assert rec["unique_support"] and int(rec["n_min_supports"]) == n_sup == 1
        assert rec["necessary_core"] == core == len(a)


def test_structure_matches_brute_force():
    rng = random.Random(5)
    checked = 0
    for _ in range(400):
        m = rng.randint(2, 9)
        a = [rng.choice((-1, 0, 1)) for _ in range(m)]
        b = [-x if rng.random() < 0.7 else rng.choice((-1, 0, 1)) for x in a]
        w = [rng.choice((1, 1, 2, 3)) for _ in range(m)]
        p = mkpair(a, b, w)
        if p.exact_degree() < ALPHA:
            continue
        rec = RS.structure(p, BETA, ALPHA)
        bf = brute(p, BETA)
        assert rec["gf_status"] == "OPTIMAL" and bf is not None
        k, n_sup, core = bf
        assert rec["k_star"] == k
        assert int(rec["n_min_supports"]) == n_sup
        assert rec["unique_support"] == (n_sup == 1)
        assert rec["necessary_core"] == core
        checked += 1
    assert checked >= 50
