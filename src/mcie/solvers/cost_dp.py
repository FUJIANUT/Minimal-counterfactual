"""Heterogeneous-cost alliance transitions: exact Cost-DP and a cost-scaling FPTAS.

Both solvers work on the integer linearized excess at the alliance threshold:
an issue action with gain g reduces the scaled excess by g, and a plan reaches
alliance exactly when its total gain covers the scaled initial excess (the demand)
and at least one issue keeps positive weight (the nonempty-agenda condition).

Cost-DP: dynamic program over (processed issues, capped gain, retention bit) that
stores the minimum additive cost; gains are divided by their greatest common
divisor, which preserves feasibility exactly.

Cost-FPTAS: (1) seed U by guessing the largest action cost g used by an optimal
plan; restricted to actions of cost at most g, feasibility is decided by taking
the maximum-gain allowed action on every issue subject to retention, and the
smallest feasible g gives a feasible plan of cost U with OPT <= U <= m * OPT;
(2) choose a lower bound LB on OPT (U / m, optionally raised to the value of the
linear-programming relaxation); (3) round every cost down to a multiple of
K = eps * LB / m and run a dynamic program over scaled cost that maximizes gain.
The returned plan costs at most OPT + m*K <= (1 + eps) * OPT.
"""

from __future__ import annotations

from fractions import Fraction
from math import gcd
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np

from ..model import (
    PairInstance,
    Region,
    WeightScaleLimitError,
    as_fraction,
    classify_degree,
    validate_thresholds,
)
from .common import (
    SolveResult,
    SolveStatus,
    build_pair_options,
    evaluate_pair_selection,
    linear_score,
    plan_from_selection,
)

INF = np.iinfo(np.int64).max // 4


def _lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b)


def _prepare(
    pair,
    beta,
    operators,
    costs,
    issue_costs,
    full_mod_menu,
    max_scaled_weight,
    *,
    scale_weights: bool = True,
    allowed_mod_ratings: Sequence[int] = (-1, 0, 1),
    mod_cost_mode: str = "unit",
    locked_issues: Sequence[int] = (),
):
    """Return menus, per-issue usable options (index, gain, cost, retains), and the demand."""
    menus, _ = build_pair_options(
        pair,
        operators=operators,
        full_mod_menu=full_mod_menu,
        costs=costs,
        issue_costs=issue_costs,
        max_scaled_weight=max_scaled_weight,
        scale_weights=scale_weights,
        allowed_mod_ratings=allowed_mod_ratings,
        mod_cost_mode=mod_cost_mode,
        locked_issues=locked_issues,
    )
    items = []
    demand = 0 if scale_weights else Fraction(0)
    for menu in menus:
        keep_score = linear_score(menu[0], beta)
        demand += keep_score
        opts = [(0, 0 if scale_weights else Fraction(0), Fraction(0), menu[0].retains_positive_weight)]
        for index, option in enumerate(menu[1:], start=1):
            gain = keep_score - linear_score(option, beta)
            # a non-keep action with nonpositive gain is dominated by keep
            if gain > 0:
                opts.append((index, gain, option.cost, option.retains_positive_weight))
        items.append(opts)
    return menus, items, demand


def _result(status, solver, original, original_region, started, guarantee, *, message="",
            menus=None, selected=None, beta=None, alpha=None, details=None):
    if status not in (SolveStatus.OPTIMAL, SolveStatus.APPROX_FEASIBLE) or selected is None:
        return SolveResult(status=status, solver=solver, target=Region.AR.value, objective_value=None,
                           touched_issue_count=0, plan=[], original_degree=original, post_degree=None,
                           original_region=original_region, post_region=None,
                           runtime_seconds=perf_counter() - started, guarantee=guarantee,
                           message=message, details=details or {})
    evaluation = evaluate_pair_selection(menus, selected, beta=beta, alpha=alpha)
    valid = bool(evaluation["valid"] and evaluation["region"] == Region.AR)
    if not valid:
        return SolveResult(status=SolveStatus.ERROR, solver=solver, target=Region.AR.value,
                           objective_value=None, touched_issue_count=0, plan=[], original_degree=original,
                           post_degree=evaluation.get("degree"), original_region=original_region,
                           post_region=evaluation.get("region"), runtime_seconds=perf_counter() - started,
                           guarantee=guarantee, message="reconstructed plan failed validation",
                           details=details or {}, validation=evaluation)
    return SolveResult(status=status, solver=solver, target=Region.AR.value,
                       objective_value=evaluation["cost"], touched_issue_count=evaluation["touched"],
                       plan=plan_from_selection(menus, selected), original_degree=original,
                       post_degree=evaluation["degree"], original_region=original_region,
                       post_region=evaluation["region"], runtime_seconds=perf_counter() - started,
                       guarantee=guarantee, message=message, details=details or {},
                       validation={"valid": True})


def _source_check(pair, beta, alpha):
    beta_f, alpha_f = validate_thresholds(beta, alpha)
    original = pair.exact_degree()
    return beta_f, alpha_f, original, classify_degree(original, beta_f, alpha_f)


def solve_cost_dp(
    pair: PairInstance,
    *,
    beta: Fraction | int | float | str,
    alpha: Fraction | int | float | str,
    operators: Sequence[str] = ("mod", "del"),
    costs: Mapping[str, Fraction | int | float | str] | None = None,
    issue_costs: Sequence[Fraction | int | float | str] | None = None,
    full_mod_menu: bool = True,
    max_states: int = 400_000_000,
    max_scaled_weight: int = 2_000_000,
    allowed_mod_ratings: Sequence[int] = (-1, 0, 1),
    mod_cost_mode: str = "unit",
    locked_issues: Sequence[int] = (),
) -> SolveResult:
    """Exact minimum additive cost alliance explanation (Theorem 12, exact part)."""
    started = perf_counter()
    beta_f, alpha_f = validate_thresholds(beta, alpha)
    original = pair.exact_degree()
    original_region = classify_degree(original, beta_f, alpha_f)
    if original < alpha_f:
        return _result(SolveStatus.INVALID_SOURCE, "Cost-DP", original, original_region, started, "exact",
                       message=f"source degree {original} is not in CR")
    try:
        menus, items, demand = _prepare(
            pair, beta_f, operators, costs, issue_costs, full_mod_menu,
            max_scaled_weight, scale_weights=True, allowed_mod_ratings=allowed_mod_ratings,
            mod_cost_mode=mod_cost_mode, locked_issues=locked_issues,
        )
    except WeightScaleLimitError as exc:
        return _result(SolveStatus.RESOURCE_LIMIT, "Cost-DP", original, original_region, started, "exact",
                       message=str(exc))
    if demand <= 0:
        return _result(SolveStatus.OPTIMAL, "Cost-DP", original, original_region, started, "exact",
                       menus=menus, selected=[0] * len(menus), beta=beta_f, alpha=alpha_f)
    gains = [g for opts in items for (_, g, _, _) in opts[1:]]
    if not gains:
        return _result(SolveStatus.INFEASIBLE, "Cost-DP", original, original_region, started, "exact",
                       message="no action has positive gain")
    g0 = 0
    for g in gains:
        g0 = gcd(g0, g)
    target = -(-demand // g0)  # ceil(demand / g0): exact because every gain is a multiple of g0
    scale = 1
    for opts in items:
        for (_, _, c, _) in opts:
            scale = _lcm(scale, c.denominator)
    size = target + 1
    if 2 * size * (len(items) + 1) > max_states:
        return _result(SolveStatus.RESOURCE_LIMIT, "Cost-DP", original, original_region, started, "exact",
                       message=f"state table {2 * size * (len(items) + 1)} exceeds max_states",
                       details={"target": target})
    max_possible_cost = sum(
        max(int(c * scale) for (_, _, c, _) in opts) for opts in items
    )
    if max_possible_cost < INF:
        dp = np.full((2, size), INF, dtype=np.int64)
        dp[0, 0] = 0
        history = []
        for opts in items:
            history.append(dp)
            new = np.full_like(dp, INF)
            for (_, g, c, r) in opts:
                shift = g // g0
                ci = int(c * scale)
                for b in (0, 1):
                    src = dp[b]
                    bp = b | int(r)
                    if shift == 0:
                        np.minimum(new[bp], src + ci, out=new[bp])
                        continue
                    if shift < target:
                        np.minimum(new[bp, shift:target], src[0:target - shift] + ci, out=new[bp, shift:target])
                    tail = src[max(0, target - shift):].min()
                    if tail < INF and tail + ci < new[bp, target]:
                        new[bp, target] = tail + ci
            dp = new
        best = int(dp[1, target])
        if best >= INF:
            return _result(SolveStatus.INFEASIBLE, "Cost-DP", original, original_region, started, "exact",
                           message="no legal plan covers the demand")
        # backtrack
        selected = [0] * len(items)
        b, z, val = 1, target, best
        for j in range(len(items) - 1, -1, -1):
            prev = history[j]
            found = False
            for (k, g, c, r) in items[j]:
                shift = g // g0
                ci = int(c * scale)
                for pb in (0, 1):
                    if (pb | int(r)) != b:
                        continue
                    if z < target:
                        pz = z - shift
                        if pz >= 0 and prev[pb, pz] + ci == val:
                            selected[j], b, z, val, found = k, pb, pz, val - ci, True
                    else:
                        lo = max(0, target - shift) if shift else target
                        hits = np.nonzero(prev[pb, lo:] + ci == val)[0]
                        if hits.size:
                            selected[j], b, z, val, found = k, pb, lo + int(hits[0]), val - ci, True
                    if found:
                        break
                if found:
                    break
            if not found:
                return _result(SolveStatus.ERROR, "Cost-DP", original, original_region, started, "exact",
                               message=f"backtracking failed at issue {j}")
    else:
        # Arbitrary-precision integer DP avoids overflow/sentinel collisions on large costs (e.g. 2^61).
        py_dp: list[list[int | None]] = [[None] * size, [None] * size]
        py_dp[0][0] = 0
        py_history = []
        for opts in items:
            py_history.append(py_dp)
            py_new: list[list[int | None]] = [[None] * size, [None] * size]
            for (_, g, c, r) in opts:
                shift = g // g0
                ci = int(c * scale)
                for b in (0, 1):
                    src = py_dp[b]
                    bp = b | int(r)
                    dst = py_new[bp]
                    for z in range(size):
                        cur_val = src[z]
                        if cur_val is None:
                            continue
                        nz = min(target, z + shift)
                        cand = cur_val + ci
                        if dst[nz] is None or cand < dst[nz]:
                            dst[nz] = cand
            py_dp = py_new
        best_py = py_dp[1][target]
        if best_py is None:
            return _result(SolveStatus.INFEASIBLE, "Cost-DP", original, original_region, started, "exact",
                           message="no legal plan covers the demand")
        selected = [0] * len(items)
        b, z, val = 1, target, best_py
        for j in range(len(items) - 1, -1, -1):
            prev_py = py_history[j]
            found = False
            for (k, g, c, r) in items[j]:
                shift = g // g0
                ci = int(c * scale)
                for pb in (0, 1):
                    if (pb | int(r)) != b:
                        continue
                    if z < target:
                        pz = z - shift
                        if pz >= 0 and prev_py[pb][pz] is not None and prev_py[pb][pz] + ci == val:
                            selected[j], b, z, val, found = k, pb, pz, val - ci, True
                    else:
                        lo = max(0, target - shift) if shift else target
                        for pz in range(lo, size):
                            if prev_py[pb][pz] is not None and prev_py[pb][pz] + ci == val:
                                selected[j], b, z, val, found = k, pb, pz, val - ci, True
                                break
                    if found:
                        break
                if found:
                    break
            if not found:
                return _result(SolveStatus.ERROR, "Cost-DP", original, original_region, started, "exact",
                               message=f"backtracking failed at issue {j}")
    return _result(SolveStatus.OPTIMAL, "Cost-DP", original, original_region, started, "exact",
                   menus=menus, selected=selected, beta=beta_f, alpha=alpha_f,
                   details={"demand": demand, "gain_gcd": g0, "target": target, "cost_scale": scale,
                            "states": 2 * size})


def _max_gain_plan(items, gmax):
    """Max total gain using actions of cost <= gmax with at least one retaining issue."""
    choice, total, cost = [], 0, Fraction(0)
    switch_loss, switch_issue, switch_option = None, None, None
    any_retain = False
    for j, opts in enumerate(items):
        allowed = [o for o in opts if o[2] <= gmax]
        best = max(allowed, key=lambda o: (o[1], o[3], -o[2]))
        best_ret = max((o for o in allowed if o[3]), key=lambda o: (o[1], -o[2]), default=None)
        choice.append(best)
        total += best[1]
        cost += best[2]
        any_retain = any_retain or best[3]
        if best_ret is not None:
            loss = best[1] - best_ret[1]
            if switch_loss is None or loss < switch_loss:
                switch_loss, switch_issue, switch_option = loss, j, best_ret
    if not any_retain:
        if switch_issue is None:
            return None, None, None
        old = choice[switch_issue]
        choice[switch_issue] = switch_option
        total -= switch_loss
        cost += switch_option[2] - old[2]
    return total, cost, [o[0] for o in choice]


def _exact_lp_lower_bound(items, demand: Fraction) -> tuple[Fraction, Fraction]:
    """Exact O(mL log(mL)) rational LP relaxation value and dual slope certificate."""
    segments: list[tuple[Fraction, Fraction, Fraction]] = []
    for opts in items:
        min_cost_by_gain: dict[Fraction, Fraction] = {}
        for _, g, c, _ in opts:
            gf, cf = Fraction(g), Fraction(c)
            prev = min_cost_by_gain.get(gf)
            if prev is None or cf < prev:
                min_cost_by_gain[gf] = cf
        pts = sorted(min_cost_by_gain.items())
        hull: list[tuple[Fraction, Fraction]] = []
        for gx, cx in pts:
            while len(hull) >= 2:
                g1, c1 = hull[-2]
                g2, c2 = hull[-1]
                if (c2 - c1) * (gx - g2) >= (cx - c2) * (g2 - g1):
                    hull.pop()
                else:
                    break
            hull.append((gx, cx))
        for (g1, c1), (g2, c2) in zip(hull, hull[1:]):
            dg = g2 - g1
            dc = c2 - c1
            if dg > 0:
                segments.append((dc / dg, dg, dc))

    segments.sort(key=lambda seg: seg[0])
    rem = Fraction(demand)
    lp_val = Fraction(0)
    mu = Fraction(0)
    for slope, dg, dc in segments:
        if rem <= 0:
            break
        mu = slope
        if dg <= rem:
            lp_val += dc
            rem -= dg
        else:
            lp_val += slope * rem
            rem = Fraction(0)
            break
    if rem > 0:
        raise RuntimeError("LP cover relaxation is infeasible despite feasible bottleneck seed")

    dual_val = mu * Fraction(demand)
    for opts in items:
        dual_val -= max(mu * Fraction(g) - Fraction(c) for _, g, c, _ in opts)
    if dual_val != lp_val or dual_val < 0:
        raise RuntimeError(f"LP dual certificate mismatch: primal={lp_val}, dual={dual_val}")
    return lp_val, mu


def solve_cost_fptas(
    pair: PairInstance,
    *,
    beta: Fraction | int | float | str,
    alpha: Fraction | int | float | str,
    eps: Fraction | int | float | str,
    operators: Sequence[str] = ("mod", "del"),
    costs: Mapping[str, Fraction | int | float | str] | None = None,
    issue_costs: Sequence[Fraction | int | float | str] | None = None,
    full_mod_menu: bool = True,
    use_lp_bound: bool = True,
    max_states: int = 400_000_000,
    max_scaled_weight: int = 2_000_000,
    allowed_mod_ratings: Sequence[int] = (-1, 0, 1),
    mod_cost_mode: str = "unit",
    locked_issues: Sequence[int] = (),
) -> SolveResult:
    """(1 + eps)-approximate minimum-cost alliance explanation (Theorem 12, FPTAS part)."""
    del max_scaled_weight  # Cost-FPTAS uses exact rational weights and gains directly.
    started = perf_counter()
    eps_f = as_fraction(eps)
    if eps_f <= 0:
        raise ValueError("eps must be positive")
    guarantee = f"(1+{eps_f})-approximation"
    beta_f, alpha_f, original, original_region = _source_check(pair, beta, alpha)
    if original < alpha_f:
        return _result(SolveStatus.INVALID_SOURCE, "Cost-FPTAS", original, original_region, started, guarantee,
                       message=f"source degree {original} is not in CR")
    menus, items, demand = _prepare(
        pair, beta_f, operators, costs, issue_costs, full_mod_menu,
        0, scale_weights=False, allowed_mod_ratings=allowed_mod_ratings,
        mod_cost_mode=mod_cost_mode, locked_issues=locked_issues,
    )
    m = len(items)
    if demand <= 0:
        return _result(SolveStatus.OPTIMAL, "Cost-FPTAS", original, original_region, started, guarantee,
                       menus=menus, selected=[0] * m, beta=beta_f, alpha=alpha_f)
    # (1) seed: smallest feasible bottleneck cost, by binary search (feasibility is monotone)
    candidates = sorted({o[2] for opts in items for o in opts[1:]})
    lo, hi, seed = 0, len(candidates) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        total, cost, sel = _max_gain_plan(items, candidates[mid])
        if total is not None and total >= demand:
            seed, hi = (candidates[mid], cost, sel), mid - 1
        else:
            lo = mid + 1
    if seed is None:
        return _result(SolveStatus.INFEASIBLE, "Cost-FPTAS", original, original_region, started, guarantee,
                       message="no legal plan covers the demand")
    g_star, upper, _ = seed
    # (2) exact lower bound
    lower = upper / m
    lp, mu, lp_seconds = None, None, 0.0
    if use_lp_bound:
        t_lp = perf_counter()
        lp, mu = _exact_lp_lower_bound(items, demand)
        lp_seconds = perf_counter() - t_lp
    if lp is not None and lp > upper:
        raise RuntimeError(f"LP lower bound {lp} exceeded feasible upper bound {upper}")
    if lp is not None and lp > lower:
        lower = lp
    if lower <= 0:
        lower = upper / m
    # (3) cost scaling
    k = eps_f * lower / m
    cmax = int(upper / k)
    if 2 * (cmax + 1) * (m + 1) > max_states:
        return _result(SolveStatus.RESOURCE_LIMIT, "Cost-FPTAS", original, original_region, started, guarantee,
                       message=f"scaled table {2 * (cmax + 1) * (m + 1)} exceeds max_states",
                       details={"U": str(upper), "LB": str(lower), "lp_seconds": lp_seconds,
                                "dual_mu": str(mu) if mu is not None else None, "K": str(k), "Cmax": cmax})
    scaled = []
    gain_lcm = Fraction(demand).denominator
    for opts in items:
        row = []
        for (idx, g, c, r) in opts:
            if c > upper:
                continue  # an action costlier than a feasible plan is never in a better plan
            gf = Fraction(g)
            gain_lcm = _lcm(gain_lcm, gf.denominator)
            row.append((idx, gf, int(c / k), r))
        scaled.append(row)

    demand_num = int(Fraction(demand) * gain_lcm)
    if demand_num < (1 << 60):
        dp = np.full((2, cmax + 1), -1, dtype=np.int64)
        dp[0, 0] = 0
        history = []
        for row in scaled:
            history.append(dp)
            new = np.full_like(dp, -1)
            for (_, g, sc, r) in row:
                if sc > cmax:
                    continue
                gi = min(demand_num, int(g * gain_lcm))
                for b in (0, 1):
                    src = dp[b]
                    bp = b | int(r)
                    width = cmax + 1 - sc
                    cand = np.where(src[:width] >= 0, np.minimum(src[:width] + gi, demand_num), -1)
                    np.maximum(new[bp, sc:], cand, out=new[bp, sc:])
            dp = new
        reach = np.nonzero(dp[1] >= demand_num)[0]
        if reach.size == 0:
            return _result(SolveStatus.ERROR, "Cost-FPTAS", original, original_region, started, guarantee,
                           message="scaled program found no cover although the seed is feasible")
        cbest = int(reach[0])
        selected = [0] * m
        b, cpos, val = 1, cbest, int(dp[1, cbest])
        for j in range(m - 1, -1, -1):
            prev = history[j]
            found = False
            for (idx, g, sc, r) in scaled[j]:
                pc = cpos - sc
                if pc < 0:
                    continue
                gi = min(demand_num, int(g * gain_lcm))
                for pb in (0, 1):
                    if (pb | int(r)) != b or prev[pb, pc] < 0:
                        continue
                    if min(int(prev[pb, pc]) + gi, demand_num) == val:
                        selected[j], b, cpos, val, found = idx, pb, pc, int(prev[pb, pc]), True
                        break
                if found:
                    break
            if not found:
                return _result(SolveStatus.ERROR, "Cost-FPTAS", original, original_region, started, guarantee,
                               message=f"backtracking failed at issue {j}")
    else:
        py_dp: list[list[Fraction | None]] = [[None] * (cmax + 1), [None] * (cmax + 1)]
        py_dp[0][0] = Fraction(0)
        py_history = []
        for row in scaled:
            py_history.append(py_dp)
            py_new: list[list[Fraction | None]] = [[None] * (cmax + 1), [None] * (cmax + 1)]
            for (_, g, sc, r) in row:
                if sc > cmax:
                    continue
                for b in (0, 1):
                    src = py_dp[b]
                    dst = py_new[b | int(r)]
                    for s in range(cmax + 1 - sc):
                        cur = src[s]
                        if cur is None:
                            continue
                        cand = min(demand, cur + g)
                        ns = s + sc
                        if dst[ns] is None or cand > dst[ns]:
                            dst[ns] = cand
            py_dp = py_new
        reach_py = [s for s in range(cmax + 1) if py_dp[1][s] is not None and py_dp[1][s] >= demand]
        if not reach_py:
            return _result(SolveStatus.ERROR, "Cost-FPTAS", original, original_region, started, guarantee,
                           message="scaled program found no cover although the seed is feasible")
        cbest = reach_py[0]
        selected = [0] * m
        b, cpos, val_f = 1, cbest, py_dp[1][cbest]
        for j in range(m - 1, -1, -1):
            prev_py = py_history[j]
            found = False
            for (idx, g, sc, r) in scaled[j]:
                pc = cpos - sc
                if pc < 0:
                    continue
                for pb in (0, 1):
                    if (pb | int(r)) != b or prev_py[pb][pc] is None:
                        continue
                    if min(prev_py[pb][pc] + g, demand) == val_f:
                        selected[j], b, cpos, val_f, found = idx, pb, pc, prev_py[pb][pc], True
                        break
                if found:
                    break
            if not found:
                return _result(SolveStatus.ERROR, "Cost-FPTAS", original, original_region, started, guarantee,
                               message=f"backtracking failed at issue {j}")

    exact_cost = sum((menus[j][selected[j]].cost for j in range(m)), Fraction(0))
    certified_opt = bool(exact_cost <= lower)
    final_status = SolveStatus.OPTIMAL if certified_opt else SolveStatus.APPROX_FEASIBLE
    final_guarantee = "exact-by-lower-bound" if certified_opt else guarantee
    return _result(final_status, "Cost-FPTAS", original, original_region, started, final_guarantee,
                   menus=menus, selected=selected, beta=beta_f, alpha=alpha_f,
                   details={"eps": str(eps_f), "seed_bottleneck_cost": str(g_star), "U": str(upper),
                            "LB": str(lower), "LB_source": "LP" if (lp is not None and lower == lp) else "U/m",
                            "certified_optimal": certified_opt,
                            "lp_seconds": lp_seconds, "dual_mu": str(mu) if mu is not None else None,
                            "K": str(k), "Cmax": cmax})
