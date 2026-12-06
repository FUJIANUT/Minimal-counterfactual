"""Regression tests for exact arithmetic, menu construction, and numeric limits."""

from __future__ import annotations

import itertools
import random
from fractions import Fraction

import numpy as np

from mcie.model import (
    PairInstance,
    Region,
    SituationTable,
    WeightScaleLimitError,
    classify_degree,
    integerize_weights,
)
from mcie.solvers import (
    SolveStatus,
    solve_cost_dp,
    solve_cost_fptas,
    solve_greedy_flip,
    solve_grid_dp,
    solve_pair_ilp,
    solve_safe_ilp,
    solve_unit_mod_nr,
)
from mcie.solvers.safe_budget import SafeBudgetModel


def _mkpair(a, b, w):
    m = len(a)
    return PairInstance(
        "a",
        "b",
        tuple(f"i{i}" for i in range(m)),
        np.asarray(a, dtype=np.int8),
        np.asarray(b, dtype=np.int8),
        np.asarray(w, dtype=object if any(isinstance(x, (Fraction, str)) for x in w) else np.int64),
        np.arange(m),
    )


def test_tiny_costs_and_cost_scale_invariance():
    # Tiny costs: the optimum aligns issue 3 alone at cost 3e-13.
    p = _mkpair([1, 1, 1], [-1, -1, -1], [1, 1, 3])
    base_costs = [
        Fraction(10_000, 10**13),
        Fraction(3, 10**13),
        Fraction(3, 10**13),
    ]
    beta, alpha, eps = Fraction(3, 4), Fraction(1), Fraction(1, 4)

    dp = solve_cost_dp(p, beta=beta, alpha=alpha, operators=("mod",), issue_costs=base_costs)
    assert dp.status == SolveStatus.OPTIMAL
    assert dp.objective_value == Fraction(3, 10**13)

    for use_lp in (True, False):
        for scale in (Fraction(1), Fraction(10**13), Fraction(1, 10**7), Fraction(7, 11)):
            scaled_costs = [c * scale for c in base_costs]
            approx = solve_cost_fptas(
                p,
                beta=beta,
                alpha=alpha,
                eps=eps,
                operators=("mod",),
                issue_costs=scaled_costs,
                use_lp_bound=use_lp,
            )
            assert approx.status in (SolveStatus.OPTIMAL, SolveStatus.APPROX_FEASIBLE)
            assert approx.post_region == Region.AR
            assert "lp_seconds" in approx.details
            if use_lp:
                assert approx.details["dual_mu"] is not None
            else:
                assert approx.details["dual_mu"] is None
                assert approx.details["lp_seconds"] == 0.0
            assert approx.objective_value <= (1 + eps) * dp.objective_value * scale
            assert approx.objective_value == dp.objective_value * scale


def test_cheapest_action_kept_for_identical_outcomes():
    p = _mkpair([1, 1], [-1, 1], [1, 1])
    beta, alpha = Fraction(1, 4), Fraction(1, 2)
    for costs, expected in (
        ({"del": 3, "rew": 1}, Fraction(1)),
        ({"del": 1, "rew": 3}, Fraction(1)),
    ):
        dp = solve_cost_dp(p, beta=beta, alpha=alpha, operators=("del", "rew"), costs=costs)
        fp = solve_cost_fptas(
            p, beta=beta, alpha=alpha, eps=Fraction(1, 10), operators=("del", "rew"), costs=costs
        )
        ilp = solve_pair_ilp(
            p, target="AR", beta=beta, alpha=alpha, operators=("del", "rew"), costs=costs
        )
        assert dp.status == ilp.status == SolveStatus.OPTIMAL
        assert fp.status in (SolveStatus.OPTIMAL, SolveStatus.APPROX_FEASIBLE)
        assert dp.objective_value == fp.objective_value == ilp.objective_value == expected


def test_exact_proportional_rational_weights():
    w_small = [1, 2]
    w_tiny = [Fraction(1, 1_500_000), Fraction(1, 750_000)]
    assert integerize_weights(w_tiny).tolist() == [1, 2]

    p_small = _mkpair([1, 1], [-1, -1], w_small)
    p_tiny = _mkpair([1, 1], [-1, -1], w_tiny)
    assert p_small.exact_degree() == p_tiny.exact_degree() == Fraction(1)

    beta, alpha = Fraction(1, 3), Fraction(3, 4)
    for solver_fn in (
        lambda p: solve_greedy_flip(p, beta=beta, alpha=alpha, operators=("mod",)),
        lambda p: solve_cost_dp(p, beta=beta, alpha=alpha, operators=("mod",)),
        lambda p: solve_cost_fptas(p, beta=beta, alpha=alpha, eps=Fraction(1, 10), operators=("mod",)),
        lambda p: solve_pair_ilp(p, target="AR", beta=beta, alpha=alpha, operators=("mod",)),
    ):
        r1 = solver_fn(p_small)
        r2 = solver_fn(p_tiny)
        assert r1.status.is_feasible and r2.status.is_feasible
        assert r1.objective_value == r2.objective_value == Fraction(1)


def test_large_coprime_rational_weights_scaling_behavior():
    p = _mkpair([1, 1, 1], [-1, -1, -1], [Fraction(1, 10**9 + 7), Fraction(2, 10**9 + 9), Fraction(3, 10**9 + 21)])
    beta, alpha = Fraction(1, 3), Fraction(3, 4)

    # GreedyFlip and Cost-FPTAS work without integer weight scaling.
    gf = solve_greedy_flip(p, beta=beta, alpha=alpha, operators=("mod",))
    fp = solve_cost_fptas(
        p, beta=beta, alpha=alpha, eps=Fraction(1, 10), operators=("mod",), issue_costs=[5, 2, 1]
    )
    assert gf.status == SolveStatus.OPTIMAL
    assert fp.status in (SolveStatus.OPTIMAL, SolveStatus.APPROX_FEASIBLE)

    # Solvers that rely on integerized DP/ILP weights explicitly report RESOURCE_LIMIT.
    assert solve_grid_dp(p, beta=beta, alpha=alpha, operators=("mod",)).status == SolveStatus.RESOURCE_LIMIT
    assert solve_cost_dp(p, beta=beta, alpha=alpha, operators=("mod",)).status == SolveStatus.RESOURCE_LIMIT
    assert solve_pair_ilp(p, target="AR", beta=beta, alpha=alpha, operators=("mod",)).status == SolveStatus.RESOURCE_LIMIT


def test_cost_dp_and_fptas_handle_2_pow_61_values():
    big = 2**61
    p1 = _mkpair([1], [-1], [1])
    dp1 = solve_cost_dp(p1, beta=Fraction(1, 4), alpha=Fraction(3, 4), operators=("mod",), issue_costs=[big])
    assert dp1.status == SolveStatus.OPTIMAL
    assert dp1.objective_value == Fraction(big)

    p2 = _mkpair([1, 1, 1, 1], [-1, -1, -1, 1], [1, 1, 1, 1])  # D0 = 3/4
    dp2 = solve_cost_dp(
        p2, beta=Fraction(1, 4), alpha=Fraction(3, 4), operators=("mod",),
        issue_costs=[big + 5, big + 7, big + 9, 1],
    )
    assert dp2.status == SolveStatus.OPTIMAL
    assert dp2.objective_value == Fraction(2 * big + 12)


def test_raw_input_exhaustive_oracle_with_distinct_del_rew_costs():
    # Independent oracle starting from raw weights, attitudes, and per-operator costs (no build_pair_options).
    rng = random.Random(99)
    for _ in range(30):
        m = rng.randint(2, 4)
        a = [rng.choice((-1, 0, 1)) for _ in range(m)]
        b = [-x if rng.random() < 0.8 else rng.choice((-1, 0, 1)) for x in a]
        w = [
            Fraction(rng.randint(1, 4), rng.choice((1_500_000, 750_000)))
            for _ in range(m)
        ]
        p = _mkpair(a, b, w)
        beta, alpha = Fraction(1, 4), Fraction(3, 4)
        if p.exact_degree() < alpha:
            continue
        costs = {"mod": Fraction(rng.randint(1, 6)), "del": Fraction(rng.randint(1, 6)), "rew": Fraction(rng.randint(1, 6))}
        # Enumerate raw actions per issue: keep, mod a, mod b, del, rew_0
        raw_menus = []
        for t in range(m):
            opts = [(w[t], abs(a[t] - b[t]), Fraction(0))]
            for r in (-1, 0, 1):
                if r != a[t]:
                    opts.append((w[t], abs(r - b[t]), costs["mod"]))
                if r != b[t]:
                    opts.append((w[t], abs(a[t] - r), costs["mod"]))
            opts.append((Fraction(0), 0, costs["del"]))
            opts.append((Fraction(0), 0, costs["rew"]))
            raw_menus.append(opts)
        best = None
        for choice in itertools.product(*raw_menus):
            tw = sum(o[0] for o in choice)
            if tw <= 0:
                continue
            deg = sum(o[0] * o[1] for o in choice) / (2 * tw)
            if deg <= beta:
                tc = sum(o[2] for o in choice)
                if best is None or tc < best:
                    best = tc
        dp = solve_cost_dp(p, beta=beta, alpha=alpha, operators=("mod", "del", "rew"), costs=costs)
        fp = solve_cost_fptas(p, beta=beta, alpha=alpha, eps=Fraction(1, 10), operators=("mod", "del", "rew"), costs=costs)
        ilp = solve_pair_ilp(p, target="AR", beta=beta, alpha=alpha, operators=("mod", "del", "rew"), costs=costs)
        if best is None:
            assert dp.status == fp.status == ilp.status == SolveStatus.INFEASIBLE
        else:
            assert dp.status == ilp.status == SolveStatus.OPTIMAL
            assert fp.status in (SolveStatus.OPTIMAL, SolveStatus.APPROX_FEASIBLE)
            if fp.status == SolveStatus.OPTIMAL:
                assert fp.objective_value == best
            assert dp.objective_value == ilp.objective_value == best
            assert best <= fp.objective_value <= Fraction(11, 10) * best

    # Also exercise the arbitrary-precision Fraction DP branch inside Cost-FPTAS (demand >= 2^60).
    pw = _mkpair([1, 1, 1], [-1, -1, -1], [Fraction(2**60), Fraction(2**60), Fraction(2**61)])
    fpw = solve_cost_fptas(
        pw, beta=Fraction(1, 4), alpha=Fraction(3, 4), eps=Fraction(1, 4),
        operators=("mod",), issue_costs=[10, 5, 3],
    )
    assert fpw.status in (SolveStatus.OPTIMAL, SolveStatus.APPROX_FEASIBLE)
    assert fpw.objective_value == Fraction(8)
    assert fpw.post_degree == Fraction(1, 4)


def test_unit_mod_nr_matches_griddp_and_ilp_ternary_and_binary():
    rng = random.Random(20261122)
    checked_t, checked_b = 0, 0
    for _ in range(300):
        m = rng.randint(1, 12)
        b20 = rng.randint(1, 8)
        a20 = rng.randint(b20 + 2, 19)
        beta, alpha = Fraction(b20, 20), Fraction(a20, 20)
        eps = Fraction(0) if checked_t % 3 else Fraction(1, 20)
        robust = bool(eps)

        # Ternary instance
        a = [rng.choice((-1, 0, 1)) for _ in range(m)]
        b = [rng.choice((-1, 0, 1)) for _ in range(m)]
        pt = _mkpair(a, b, [3] * m)
        if pt.exact_degree() >= alpha:
            u = solve_unit_mod_nr(pt, beta=beta, alpha=alpha, epsilon=eps, transition_robust=robust)
            g = solve_grid_dp(pt, beta=beta, alpha=alpha, epsilon=eps, transition_robust=robust, operators=("mod",))
            assert u.status == g.status
            assert u.objective_value == g.objective_value
            checked_t += 1

        # Binary (-1, +1) instance with binary-restricted modifications
        ab = [rng.choice((-1, 1)) for _ in range(m)]
        bb = [rng.choice((-1, 1)) for _ in range(m)]
        pb = _mkpair(ab, bb, [1] * m)
        if pb.exact_degree() >= alpha:
            ub = solve_unit_mod_nr(
                pb, beta=beta, alpha=alpha, epsilon=eps, transition_robust=robust, allowed_mod_ratings=(-1, 1)
            )
            ilpb = solve_pair_ilp(
                pb, target="NR", beta=beta, alpha=alpha, epsilon=eps, transition_robust=robust,
                operators=("mod",), allowed_mod_ratings=(-1, 1),
            )
            assert ub.status == ilpb.status
            assert ub.objective_value == ilpb.objective_value
            checked_b += 1
    assert checked_t >= 60 and checked_b >= 60


def test_safe_budget_exclude_policy_and_balance_concessions():
    # Agent 0 and 1 have 3 issues; issue 0 is unobserved for bystander 2; agent 3 shares no issue with agent 0.
    ratings = np.asarray(
        [
            [1, 1, 1],
            [-1, -1, -1],
            [1, 1, -1],
            [0, 0, -1],
        ],
        dtype=np.int8,
    )
    observed = np.asarray(
        [
            [True, True, True],
            [True, True, True],
            [False, True, True],
            [False, False, False],
        ],
        dtype=bool,
    )
    st = SituationTable("mask-toy", ratings, observed, ("a0", "a1", "a2", "a3"), ("i0", "i1", "i2"))
    beta, alpha = Fraction(1, 4), Fraction(3, 4)

    model = SafeBudgetModel(st, "a0", "a1", beta, alpha, Region.AR, missing_policy="exclude")
    assert model.size["unclassified_incident_pairs"] == 2  # (a0, a3) and (a1, a3)
    res = model.solve("changes", cost_cap=3, balance_concessions=True)
    assert res["status"] == "OPTIMAL"
    assert res["target_reached"] is True
    na = sum(1 for act in res["actions"] if act["agent_id"] == "a0")
    nb = sum(1 for act in res["actions"] if act["agent_id"] == "a1")
    assert abs(na - nb) <= 1

    # Full-table exact audit agrees with incident count
    raw_actions = [(act["issue_index"], act["agent_index"], act["new_rating"]) for act in res["actions"]]
    audit = model.evaluate(raw_actions, audit_all=True)
    assert audit["full_table_bystander_changes"] == res["bystander_changes"]


def test_fixed_band_mod_nr_matches_grid_dp_on_random_weighted_pairs():
    from mcie.solvers import solve_fixed_band_mod_nr

    rng = np.random.default_rng(20261126)
    checked = 0
    for _ in range(120):
        m = int(rng.integers(2, 14))
        ra = rng.choice([-1, 0, 1], size=m).astype(np.int8)
        rb = rng.choice([-1, 0, 1], size=m).astype(np.int8)
        w = rng.integers(1, 20, size=m)
        pair = PairInstance("a", "b", tuple(f"i{k}" for k in range(m)), ra, rb, w, np.arange(m))
        b_num = int(rng.integers(1, 8))
        a_num = int(rng.integers(b_num + 1, 15))
        beta, alpha = Fraction(b_num, 16), Fraction(a_num, 16)
        if pair.exact_degree() < alpha:
            continue
        for ratings in ((-1, 0, 1), (-1, 1)):
            if ratings == (-1, 1) and ((ra == 0).any() or (rb == 0).any()):
                continue
            fb = solve_fixed_band_mod_nr(pair, beta=beta, alpha=alpha, allowed_mod_ratings=ratings)
            gdp = solve_grid_dp(pair, beta=beta, alpha=alpha, operators=("mod",), allowed_mod_ratings=ratings)
            assert fb.status == gdp.status
            assert fb.objective_value == gdp.objective_value
            checked += 1
    assert checked >= 30

    # Unreachable-distance counterexample: w=(3,1), (+1,-1),(0,0), (1/5, 3/10) -> INFEASIBLE
    ce = _mkpair([1, 0], [-1, 0], [3, 1])
    assert solve_fixed_band_mod_nr(ce, beta=Fraction(1, 5), alpha=Fraction(3, 10)).status == SolveStatus.INFEASIBLE
    assert solve_grid_dp(ce, beta=Fraction(1, 5), alpha=Fraction(3, 10), operators=("mod",)).status == SolveStatus.INFEASIBLE
    assert solve_pair_ilp(ce, target="NR", beta=Fraction(1, 5), alpha=Fraction(3, 10), operators=("mod",)).status == SolveStatus.INFEASIBLE

    # Fractional rational weights with non-empty heavy set
    pr = _mkpair([1, 1, 0, -1], [-1, -1, 0, 1], [Fraction(7, 10), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10)])
    fbr = solve_fixed_band_mod_nr(pr, beta=Fraction(1, 4), alpha=Fraction(3, 4))
    gdpr = solve_grid_dp(pr, beta=Fraction(1, 4), alpha=Fraction(3, 4), operators=("mod",))
    assert fbr.status == gdpr.status == SolveStatus.OPTIMAL
    assert fbr.objective_value == gdpr.objective_value == Fraction(1)


def test_ilp_model_error_vs_true_infeasible_and_fptas_approx_status():
    from mcie.solvers import solve_fixed_band_mod_nr

    # 1. Extreme denominator threshold: exact solvers return OPTIMAL=1, ILP reports MODEL_ERROR (never INFEASIBLE)
    p1 = _mkpair([1], [-1], [1])
    beta_ext = Fraction(1, 3)
    alpha_ext = Fraction(1, 2) + Fraction(1, 10**15)
    assert solve_fixed_band_mod_nr(p1, beta=beta_ext, alpha=alpha_ext).status == SolveStatus.OPTIMAL
    assert solve_grid_dp(p1, beta=beta_ext, alpha=alpha_ext, operators=("mod",)).status == SolveStatus.OPTIMAL
    ilp_ext = solve_pair_ilp(p1, target="NR", beta=beta_ext, alpha=alpha_ext, operators=("mod",))
    assert ilp_ext.status == SolveStatus.MODEL_ERROR

    # 2. Genuinely infeasible NR instance: reachable degrees {0, 1/2, 1} miss (1/3, 2/5)
    beta_inf, alpha_inf = Fraction(1, 3), Fraction(2, 5)
    assert solve_fixed_band_mod_nr(p1, beta=beta_inf, alpha=alpha_inf).status == SolveStatus.INFEASIBLE
    assert solve_grid_dp(p1, beta=beta_inf, alpha=alpha_inf, operators=("mod",)).status == SolveStatus.INFEASIBLE
    assert solve_pair_ilp(p1, target="NR", beta=beta_inf, alpha=alpha_inf, operators=("mod",)).status == SolveStatus.INFEASIBLE

    # 3. Cost-FPTAS returns APPROX_FEASIBLE (not OPTIMAL) when strictly suboptimal within (1 + eps)OPT
    p_sub = _mkpair([1] * 6, [-1] * 6, [1] * 6)
    costs_sub = [4, 4, 4, 5, 5, 5]  # need 4 flips for beta=1/3 -> OPT = 4+4+4+5 = 17
    dp_sub = solve_cost_dp(p_sub, beta=Fraction(1, 3), alpha=Fraction(2, 3), operators=("mod",), issue_costs=costs_sub)
    assert dp_sub.status == SolveStatus.OPTIMAL and dp_sub.objective_value == Fraction(17)
    fp_sub = solve_cost_fptas(
        p_sub, beta=Fraction(1, 3), alpha=Fraction(2, 3), eps=Fraction(1, 2),
        operators=("mod",), issue_costs=costs_sub, use_lp_bound=False,
    )
    assert fp_sub.status in (SolveStatus.OPTIMAL, SolveStatus.APPROX_FEASIBLE)
    if fp_sub.objective_value > dp_sub.objective_value:
        assert fp_sub.status == SolveStatus.APPROX_FEASIBLE


def test_unbounded_cost_safe_z_reduction_exhaustive_q3():
    # Corollary 15 check on 6-vertex graphs (q = 3, m = 9, fixed thresholds (1/3, 2/3), no cost cap)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_fable5_checks as rfc

    graphs = [
        [],  # empty graph on 6 vertices -> alpha = 6 >= 3 (feasible)
        [(u, v) for u in range(6) for v in range(u + 1, 6)],  # K_6 -> alpha = 1 < 3 (infeasible)
        [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)],  # two K_3 -> alpha = 2 < 3 (infeasible)
        [(0, 1), (2, 3), (4, 5)],  # perfect matching -> alpha = 3 >= 3 (feasible)
    ]
    for edges0 in graphs:
        adj = {u: set() for u in range(6)}
        for u, v in edges0:
            adj[u].add(v)
            adj[v].add(u)
        alpha_g = max(
            sz for sz in range(7) for S in itertools.combinations(range(6), sz)
            if all(v not in adj[u] for i, u in enumerate(S) for v in S[i + 1 :])
        )
        st_u, q = rfc._build_safe_reduction_table(6, edges0, 3, include_z=True)
        mdl = SafeBudgetModel(st_u, "ag_0", "ag_1", Fraction(1, 3), Fraction(2, 3), "AR", missing_policy="error")
        res = mdl.solve("cost", h=0, cost_cap=None, time_limit=30)
        if alpha_g >= 3:
            assert res["status"] == "OPTIMAL" and res["cost"] == q
        else:
            assert res["status"] == "INFEASIBLE"

        # Also verify extended Corollary 15 (lock_weights=True) with mod + del + rew + rew_half!
        st_lock, q_lock = rfc._build_safe_reduction_table(
            6, edges0, 3, include_z=True, lock_weights=True
        )
        res_lock = solve_safe_ilp(
            st_lock,
            agent_a="ag_0",
            agent_b="ag_1",
            target="AR",
            beta=Fraction(1, 3),
            alpha=Fraction(2, 3),
            operators=("mod", "del", "rew", "rew_half"),
            costs={"mod": 1, "del": 1, "rew": 1, "rew_half": 1},
        )
        if alpha_g >= 3:
            assert res_lock.status == SolveStatus.OPTIMAL
            assert res_lock.objective_value == Fraction(q_lock)
            assert all(act.kind == "mod" for act in res_lock.plan)
        else:
            assert res_lock.status == SolveStatus.INFEASIBLE


def test_safe_ilp_and_budget_model_error_and_mixed_del_rew_pricing():
    # 1. Extreme denominator threshold on Safe solvers -> MODEL_ERROR (never false INFEASIBLE)
    ratings_ext = np.asarray([[1, 1], [-1, 1], [1, -1]], dtype=np.int8)
    st_ext = SituationTable(
        "safe-ext", ratings_ext, np.ones_like(ratings_ext, dtype=bool), ("a", "b", "c"), ("i0", "i1")
    )
    beta_ext = Fraction(1, 6)
    alpha_ext = Fraction(1, 4) + Fraction(1, 10**15)

    res_ilp = solve_safe_ilp(
        st_ext, agent_a="a", agent_b="b", target="NR", beta=beta_ext, alpha=alpha_ext, operators=("mod",)
    )
    assert res_ilp.status == SolveStatus.MODEL_ERROR

    mdl_ext = SafeBudgetModel(st_ext, "a", "b", beta_ext, alpha_ext, "NR")
    # Exact evaluator confirms plan [(0, 0, 0)] is hard-safe feasible!
    ev = mdl_ext.evaluate([(0, 0, 0)], audit_all=True)
    assert ev["target_reached"] is True and ev["bystander_changes"] == 0
    res_budget = mdl_ext.solve("cost", h=0)
    assert res_budget["status"] == "MODEL_ERROR"

    # 2. Genuinely infeasible Safe instance -> INFEASIBLE
    ratings_inf = np.asarray([[1, 1], [-1, -1], [-1, -1]], dtype=np.int8)
    st_inf = SituationTable(
        "safe-inf", ratings_inf, np.ones_like(ratings_inf, dtype=bool), ("a", "b", "c"), ("i0", "i1")
    )
    assert (
        solve_safe_ilp(
            st_inf, agent_a="a", agent_b="b", target="AR", beta=Fraction(1, 4), alpha=Fraction(3, 4), operators=("mod",)
        ).status
        == SolveStatus.INFEASIBLE
    )
    assert SafeBudgetModel(st_inf, "a", "b", Fraction(1, 4), Fraction(3, 4), "AR").solve("cost", h=0)["status"] == "INFEASIBLE"

    # 3. Mixed del + rew pricing monotonicity in solve_safe_ilp
    ratings_mix = np.asarray([[1, 1], [-1, 1], [0, 0]], dtype=np.int8)
    st_mix = SituationTable(
        "safe-mix", ratings_mix, np.ones_like(ratings_mix, dtype=bool), ("a", "b", "c"), ("i0", "i1")
    )
    r_rew = solve_safe_ilp(
        st_mix, agent_a="a", agent_b="b", target="AR", beta=Fraction(1, 4), alpha=Fraction(1, 2),
        operators=("rew",), costs={"del": 9, "rew": 1},
    )
    r_del = solve_safe_ilp(
        st_mix, agent_a="a", agent_b="b", target="AR", beta=Fraction(1, 4), alpha=Fraction(1, 2),
        operators=("del",), costs={"del": 9, "rew": 1},
    )
    r_both = solve_safe_ilp(
        st_mix, agent_a="a", agent_b="b", target="AR", beta=Fraction(1, 4), alpha=Fraction(1, 2),
        operators=("del", "rew"), costs={"del": 9, "rew": 1},
    )
    assert r_rew.status == r_del.status == r_both.status == SolveStatus.OPTIMAL
    assert r_rew.objective_value == Fraction(1)
    assert r_del.objective_value == Fraction(9)
    assert r_both.objective_value == Fraction(1)
    assert r_both.plan[0].kind == "rew" and r_both.plan[0].action_id == "rew_0"


def test_fixed_band_nr_deep_narrow_band_no_recursion_error_and_heavy_limit():
    from mcie.solvers import solve_fixed_band_mod_nr

    # 1. m = 1,100 equal-weight narrow band: exact O(m) fast path -> OPTIMAL = 550
    p1100 = _mkpair([1] * 1100, [-1] * 1100, [1] * 1100)
    r1100 = solve_fixed_band_mod_nr(p1100, beta=Fraction(1099, 2200), alpha=Fraction(1101, 2200))
    assert r1100.status == SolveStatus.OPTIMAL
    assert r1100.objective_value == Fraction(550)

    # 2. m = 1,200 with allowed_mod_ratings=() forces all 1,200 issues into iterative heavy stack -> INFEASIBLE (no RecursionError)
    p1200 = _mkpair([1] * 1200, [-1] * 1200, [1] * 1200)
    r1200 = solve_fixed_band_mod_nr(
        p1200, beta=Fraction(1199, 2400), alpha=Fraction(1201, 2400), allowed_mod_ratings=()
    )
    assert r1200.status == SolveStatus.INFEASIBLE
    assert r1200.details["n_heavy"] == 1200

    # 3. Heavy-issue state cap returns RESOURCE_LIMIT cleanly on non-equal heavy weights
    p_heavy = _mkpair([1] * 14, [-1] * 14, [100, 101] * 7)
    r_cap = solve_fixed_band_mod_nr(
        p_heavy, beta=Fraction(703, 1407), alpha=Fraction(704, 1407), max_heavy_states=200
    )
    assert r_cap.status == SolveStatus.RESOURCE_LIMIT


def test_magnitude_cost_fixed_band_nr_rew_double_locked_and_non_worsening_safe():
    from mcie.solvers import solve_fixed_band_mod_nr
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_fable5_checks as rfc

    # 1. FixedBandNR and UnitModNR under magnitude cost |Delta r| match GridDP and ILP on random weighted instances
    rng = np.random.default_rng(20261201)
    checked = 0
    for _ in range(160):
        m = int(rng.integers(2, 12))
        ra = rng.choice([-1, 0, 1], size=m).astype(np.int8)
        rb = rng.choice([-1, 0, 1], size=m).astype(np.int8)
        w = rng.integers(1, 25, size=m) if checked % 2 else np.ones(m, dtype=np.int64) * 3
        pair = PairInstance("a", "b", tuple(f"i{k}" for k in range(m)), ra, rb, w, np.arange(m))
        b_num = int(rng.integers(1, 7))
        a_num = int(rng.integers(b_num + 1, 15))
        beta, alpha = Fraction(b_num, 16), Fraction(a_num, 16)
        if pair.exact_degree() < alpha:
            continue
        fb = solve_fixed_band_mod_nr(pair, beta=beta, alpha=alpha, mod_cost_mode="magnitude")
        gdp = solve_grid_dp(pair, beta=beta, alpha=alpha, operators=("mod",), mod_cost_mode="magnitude")
        ilp = solve_pair_ilp(pair, target="NR", beta=beta, alpha=alpha, operators=("mod",), mod_cost_mode="magnitude")
        assert fb.status == gdp.status == ilp.status
        assert fb.objective_value == gdp.objective_value == ilp.objective_value
        checked += 1
    assert checked >= 35

    # 2. Upward reweighting (rew_double) + locked core-interest issues:
    # 2 locked opposite-vote issues (d=1, w=1) + 2 actionable agreed issues (d=0, w=1), D0 = 2/4 = 1/2 >= alpha=1/2.
    # Doubling both agreed issues raises W to 6 while keeping numerator 2 -> D = 2/6 = 1/3 <= beta = 1/3!
    p_up = _mkpair([1, 1, 1, 1], [-1, -1, 1, 1], [1, 1, 1, 1])
    dp_up = solve_cost_dp(
        p_up, beta=Fraction(1, 3), alpha=Fraction(1, 2),
        operators=("mod", "rew_double"), locked_issues=(0, 1),
    )
    fp_up = solve_cost_fptas(
        p_up, beta=Fraction(1, 3), alpha=Fraction(1, 2), eps=Fraction(1, 5),
        operators=("mod", "rew_double"), locked_issues=(0, 1),
    )
    ilp_up = solve_pair_ilp(
        p_up, target="AR", beta=Fraction(1, 3), alpha=Fraction(1, 2),
        operators=("mod", "rew_double"), locked_issues=(0, 1),
    )
    assert dp_up.status == ilp_up.status == SolveStatus.OPTIMAL
    assert dp_up.objective_value == fp_up.objective_value == ilp_up.objective_value == Fraction(2)
    assert all(act.action_id == "rew_double" for act in dp_up.plan)

    # 3. Non-worsening MCIE-Safe+ preserves Theorem 14 exact independent-set reduction at budget k = q
    for edges0, has_indep in (
        ([(0, 1), (2, 3), (4, 5)], True),
        ([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)], False),
    ):
        st_b, k = rfc._build_safe_reduction_table(6, edges0, 3, include_z=False)
        mdl_nw = SafeBudgetModel(
            st_b, "ag_0", "ag_1", Fraction(1, 3), Fraction(2, 3), "AR",
            missing_policy="error", non_worsening=True,
        )
        res_nw = mdl_nw.solve("cost", h=0, cost_cap=k, time_limit=30)
        assert (res_nw["status"] == "OPTIMAL" and res_nw["cost"] <= k) == has_indep
        if has_indep:
            assert res_nw["bystander_worsenings"] == 0
