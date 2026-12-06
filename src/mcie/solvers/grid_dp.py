"""Exact (W,N2) dynamic program for finite-menu neutrality transitions."""

from __future__ import annotations

from fractions import Fraction
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np

from ..model import (
    PairInstance,
    Region,
    WeightScaleLimitError,
    as_fraction,
    classify_degree,
    exact_rational_weights,
    validate_thresholds,
)
from .common import (
    PlanAction,
    SolveResult,
    SolveStatus,
    build_pair_options,
    evaluate_pair_selection,
    plan_from_selection,
    reachable_modification_witnesses,
)


def solve_grid_dp(
    pair: PairInstance,
    *,
    beta: Fraction | int | float | str,
    alpha: Fraction | int | float | str,
    operators: Sequence[str] = ("mod",),
    costs: Mapping[str, Fraction | int | float | str] | None = None,
    epsilon: Fraction | int | float | str = 0,
    transition_robust: bool = False,
    max_states: int = 2_000_000,
    max_scaled_weight: int = 20_000,
    time_limit: float | None = None,
    allowed_mod_ratings: Sequence[int] = (-1, 0, 1),
    mod_cost_mode: str = "unit",
    locked_issues: Sequence[int] = (),
) -> SolveResult:
    """Solve finite-menu MCIE-NR exactly by sparse dynamic programming.

    States use integer ``(W,N2)`` with ``N2=2*sum(w*d)``.  Open boundaries
    are checked by exact Fraction comparisons, including robust tightening.
    """
    started = perf_counter()
    beta_f, alpha_f = validate_thresholds(beta, alpha)
    epsilon_f = as_fraction(epsilon)
    if not 0 <= epsilon_f <= 1:
        raise ValueError("epsilon must lie in [0,1]")
    lower, upper = beta_f + epsilon_f, alpha_f - epsilon_f
    original = pair.exact_degree()
    original_region = classify_degree(original, beta_f, alpha_f)
    source_guard = (
        min(Fraction(1), alpha_f + epsilon_f)
        if transition_robust
        else alpha_f
    )
    if original < source_guard:
        return SolveResult(
            status=SolveStatus.INVALID_SOURCE,
            solver="GridDP",
            target=Region.NR.value,
            objective_value=None,
            touched_issue_count=0,
            plan=[],
            original_degree=original,
            post_degree=None,
            original_region=original_region,
            post_region=None,
            runtime_seconds=perf_counter() - started,
            guarantee="exact",
            message=f"source degree {original} is below required CR guard {source_guard}",
        )
    if lower >= upper:
        return SolveResult(
            status=SolveStatus.INFEASIBLE,
            solver="GridDP",
            target=Region.NR.value,
            objective_value=None,
            touched_issue_count=0,
            plan=[],
            original_degree=original,
            post_degree=None,
            original_region=original_region,
            post_region=None,
            runtime_seconds=perf_counter() - started,
            guarantee="exact",
            message="the robust neutrality interval is empty",
            details={"effective_lower": str(lower), "effective_upper": str(upper)},
        )

    try:
        menus, integer_weights = build_pair_options(
            pair,
            operators=operators,
            full_mod_menu=True,
            costs=costs,
            max_scaled_weight=max_scaled_weight,
            allowed_mod_ratings=allowed_mod_ratings,
            mod_cost_mode=mod_cost_mode,
            locked_issues=locked_issues,
        )
    except WeightScaleLimitError as exc:
        return SolveResult(
            status=SolveStatus.RESOURCE_LIMIT,
            solver="GridDP",
            target=Region.NR.value,
            objective_value=None,
            touched_issue_count=0,
            plan=[],
            original_degree=original,
            post_degree=None,
            original_region=original_region,
            post_region=None,
            runtime_seconds=perf_counter() - started,
            guarantee="exact-if-completed",
            message=str(exc),
        )
    dp: dict[tuple[int, int], Fraction] = {(0, 0): Fraction(0)}
    parents: list[dict[tuple[int, int], tuple[tuple[int, int], int]]] = []
    states_generated = 1

    for issue_index, menu in enumerate(menus):
        next_dp: dict[tuple[int, int], Fraction] = {}
        parent: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
        for state, current_cost in dp.items():
            weight, n2 = state
            for option_index, option in enumerate(menu):
                new_state = (weight + option.post_weight, n2 + option.post_n2)
                new_cost = current_cost + option.cost
                old_cost = next_dp.get(new_state)
                if old_cost is None or new_cost < old_cost:
                    next_dp[new_state] = new_cost
                    parent[new_state] = (state, option_index)
        states_generated += len(next_dp)
        if len(next_dp) > max_states:
            return SolveResult(
                status=SolveStatus.RESOURCE_LIMIT,
                solver="GridDP",
                target=Region.NR.value,
                objective_value=None,
                touched_issue_count=0,
                plan=[],
                original_degree=original,
                post_degree=None,
                original_region=original_region,
                post_region=None,
                runtime_seconds=perf_counter() - started,
                guarantee="exact-if-completed",
                message=(
                    f"state limit exceeded after issue {issue_index}: "
                    f"{len(next_dp)} > {max_states}"
                ),
                details={"states_generated": states_generated},
            )
        if time_limit is not None and perf_counter() - started > time_limit:
            return SolveResult(
                status=SolveStatus.RESOURCE_LIMIT,
                solver="GridDP",
                target=Region.NR.value,
                objective_value=None,
                touched_issue_count=0,
                plan=[],
                original_degree=original,
                post_degree=None,
                original_region=original_region,
                post_region=None,
                runtime_seconds=perf_counter() - started,
                guarantee="exact-if-completed",
                message=f"time limit exceeded after issue {issue_index}",
                details={"states_generated": states_generated},
            )
        parents.append(parent)
        dp = next_dp

    feasible: list[tuple[Fraction, tuple[int, int]]] = []
    for state, cost in dp.items():
        weight, n2 = state
        if weight <= 0:
            continue
        degree = Fraction(n2, 2 * weight)
        if lower < degree < upper:
            feasible.append((cost, state))
    if not feasible:
        return SolveResult(
            status=SolveStatus.INFEASIBLE,
            solver="GridDP",
            target=Region.NR.value,
            objective_value=None,
            touched_issue_count=0,
            plan=[],
            original_degree=original,
            post_degree=None,
            original_region=original_region,
            post_region=None,
            runtime_seconds=perf_counter() - started,
            guarantee="exact",
            message="no reachable state lies in the open neutrality interval",
            details={
                "effective_lower": str(lower),
                "effective_upper": str(upper),
                "final_states": len(dp),
                "states_generated": states_generated,
                "scaled_total_weight": int(integer_weights.sum()),
            },
        )

    best_cost, best_state = min(feasible, key=lambda item: (item[0], item[1]))
    selected = [0] * len(menus)
    state = best_state
    for issue_index in range(len(menus) - 1, -1, -1):
        previous, option_index = parents[issue_index][state]
        selected[issue_index] = option_index
        state = previous
    if state != (0, 0):
        raise RuntimeError("GridDP backtracking did not return to the origin")

    evaluation = evaluate_pair_selection(menus, selected, beta=beta_f, alpha=alpha_f)
    robust_ok = bool(
        evaluation["valid"] and lower < evaluation["degree"] < upper
    )
    if not robust_ok:
        raise RuntimeError("independent validation rejected the GridDP optimum")
    plan = plan_from_selection(menus, selected)
    return SolveResult(
        status=SolveStatus.OPTIMAL,
        solver="GridDP",
        target=Region.NR.value,
        objective_value=best_cost,
        touched_issue_count=evaluation["touched"],
        plan=plan,
        original_degree=original,
        post_degree=evaluation["degree"],
        original_region=original_region,
        post_region=evaluation["region"],
        runtime_seconds=perf_counter() - started,
        guarantee="exact",
        details={
            "effective_lower": str(lower),
            "effective_upper": str(upper),
            "final_states": len(dp),
            "states_generated": states_generated,
            "scaled_total_weight": int(integer_weights.sum()),
        },
        validation={"valid": True, "robust_target_satisfied": robust_ok},
    )


def solve_unit_mod_nr(
    pair: PairInstance,
    *,
    beta: Fraction | int | float | str,
    alpha: Fraction | int | float | str,
    epsilon: Fraction | int | float | str = 0,
    transition_robust: bool = False,
    allowed_mod_ratings: Sequence[int] = (-1, 0, 1),
    mod_cost_mode: str = "unit",
) -> SolveResult:
    """Exact O(m) solver for equal-weight mod-only neutrality (unit or |Delta r| cost)."""
    if mod_cost_mode not in {"unit", "magnitude"}:
        raise ValueError("mod_cost_mode must be 'unit' or 'magnitude'")
    started = perf_counter()
    beta_f, alpha_f = validate_thresholds(beta, alpha)
    epsilon_f = as_fraction(epsilon)
    if not 0 <= epsilon_f <= 1:
        raise ValueError("epsilon must lie in [0,1]")
    weights = exact_rational_weights(pair.weights)
    if len(set(weights)) != 1:
        raise ValueError("solve_unit_mod_nr requires equal issue weights")
    w0 = weights[0]
    allowed = tuple(int(v) for v in allowed_mod_ratings)
    for value in allowed:
        if value not in (-1, 0, 1):
            raise ValueError(f"allowed rating must be in (-1, 0, 1); got {value}")
    allowed_set = set(allowed)

    original = pair.exact_degree()
    original_region = classify_degree(original, beta_f, alpha_f)
    source_guard = (
        min(Fraction(1), alpha_f + epsilon_f)
        if transition_robust
        else alpha_f
    )
    if original < source_guard:
        return SolveResult(
            status=SolveStatus.INVALID_SOURCE,
            solver="UnitModNR",
            target=Region.NR.value,
            objective_value=None,
            touched_issue_count=0,
            plan=[],
            original_degree=original,
            post_degree=None,
            original_region=original_region,
            post_region=None,
            runtime_seconds=perf_counter() - started,
            guarantee="exact",
            message=f"source degree {original} is below required CR guard {source_guard}",
        )
    lower, upper = beta_f + epsilon_f, alpha_f - epsilon_f
    if lower >= upper:
        return SolveResult(
            status=SolveStatus.INFEASIBLE,
            solver="UnitModNR",
            target=Region.NR.value,
            objective_value=None,
            touched_issue_count=0,
            plan=[],
            original_degree=original,
            post_degree=None,
            original_region=original_region,
            post_region=None,
            runtime_seconds=perf_counter() - started,
            guarantee="exact",
            message="the robust neutrality interval is empty",
            details={"effective_lower": str(lower), "effective_upper": str(upper)},
        )

    m = len(pair.issue_ids)
    d2 = pair.doubled_distances
    idx2 = np.flatnonzero(d2 == 2)
    idx1 = np.flatnonzero(d2 == 1)
    n2, n1 = int(len(idx2)), int(len(idx1))
    s0 = 2 * n2 + n1

    if allowed_set == {-1, 0, 1}:
        q = 2 * m * upper
        u = (q.numerator - 1) // q.denominator
        if Fraction(u) <= 2 * m * lower:
            return SolveResult(
                status=SolveStatus.INFEASIBLE,
                solver="UnitModNR",
                target=Region.NR.value,
                objective_value=None,
                touched_issue_count=0,
                plan=[],
                original_degree=original,
                post_degree=None,
                original_region=original_region,
                post_region=None,
                runtime_seconds=perf_counter() - started,
                guarantee="exact",
                message="no reachable integer grid point lies in the open neutrality interval",
                details={"effective_lower": str(lower), "effective_upper": str(upper)},
            )
        delta = s0 - u
        if delta <= 2 * n2:
            n_full = delta // 2
            n_half = delta % 2
            n_one = 0
        else:
            n_full = n2
            n_half = 0
            n_one = delta - 2 * n2
    elif allowed_set == {-1, 1} and n1 == 0:
        q_b = m * upper
        u_b = (q_b.numerator - 1) // q_b.denominator
        if Fraction(u_b) <= m * lower:
            return SolveResult(
                status=SolveStatus.INFEASIBLE,
                solver="UnitModNR",
                target=Region.NR.value,
                objective_value=None,
                touched_issue_count=0,
                plan=[],
                original_degree=original,
                post_degree=None,
                original_region=original_region,
                post_region=None,
                runtime_seconds=perf_counter() - started,
                guarantee="exact",
                message="no reachable binary grid point lies in the open neutrality interval",
                details={"effective_lower": str(lower), "effective_upper": str(upper)},
            )
        n_full = n2 - u_b
        n_half = 0
        n_one = 0
    else:
        return solve_grid_dp(
            pair,
            beta=beta_f,
            alpha=alpha_f,
            operators=("mod",),
            epsilon=epsilon_f,
            transition_robust=transition_robust,
            allowed_mod_ratings=allowed,
            mod_cost_mode=mod_cost_mode,
        )

    plan: list[PlanAction] = []
    chosen: list[tuple[int, int]] = (
        [(int(idx), 0) for idx in idx2[:n_full]]
        + ([(int(idx2[n_full]), 1)] if n_half else [])
        + [(int(idx), 0) for idx in idx1[:n_one]]
    )
    for idx, target_d2 in chosen:
        witness = reachable_modification_witnesses(
            int(pair.attitudes_a[idx]),
            int(pair.attitudes_b[idx]),
            allowed_ratings=allowed,
        )[target_d2]
        step_cost = (
            Fraction(abs(int(witness["new_rating"]) - int(witness["old_rating"])))
            if mod_cost_mode == "magnitude"
            else Fraction(1)
        )
        plan.append(
            PlanAction(
                issue_index=idx,
                issue_id=pair.issue_ids[idx],
                action_id=f"mod_d{target_d2}",
                kind="mod",
                post_weight=w0,
                post_n2=w0 * target_d2,
                cost=step_cost,
                metadata=witness,
            )
        )
    drop = 2 * n_full + n_half + n_one
    post_degree = Fraction(s0 - drop, 2 * m)
    if not (lower < post_degree < upper):
        raise RuntimeError("UnitModNR produced a degree outside the neutrality band")
    post_region = classify_degree(post_degree, beta_f, alpha_f)
    cost = sum((act.cost for act in plan), Fraction(0))
    return SolveResult(
        status=SolveStatus.OPTIMAL,
        solver="UnitModNR",
        target=Region.NR.value,
        objective_value=cost,
        touched_issue_count=len(plan),
        plan=plan,
        original_degree=original,
        post_degree=post_degree,
        original_region=original_region,
        post_region=post_region,
        runtime_seconds=perf_counter() - started,
        guarantee="exact",
        details={
            "effective_lower": str(lower),
            "effective_upper": str(upper),
            "n2": n2,
            "n1": n1,
            "allowed_mod_ratings": list(allowed),
        },
        validation={"valid": True, "robust_target_satisfied": True},
    )


def solve_fixed_band_mod_nr(
    pair: PairInstance,
    *,
    beta: Fraction | int | float | str,
    alpha: Fraction | int | float | str,
    epsilon: Fraction | int | float | str = 0,
    transition_robust: bool = False,
    allowed_mod_ratings: Sequence[int] = (-1, 0, 1),
    max_heavy_states: int = 2_000_000,
    mod_cost_mode: str = "unit",
) -> SolveResult:
    """Exact O(mL + m log m + L^{floor(1/omega)} log m) solver for mod-only NR."""
    from bisect import bisect_right
    if mod_cost_mode not in {"unit", "magnitude"}:
        raise ValueError("mod_cost_mode must be 'unit' or 'magnitude'")

    started = perf_counter()
    beta_f, alpha_f = validate_thresholds(beta, alpha)
    epsilon_f = as_fraction(epsilon)
    if not 0 <= epsilon_f <= 1:
        raise ValueError("epsilon must lie in [0,1]")
    lower, upper = beta_f + epsilon_f, alpha_f - epsilon_f
    original = pair.exact_degree()
    original_region = classify_degree(original, beta_f, alpha_f)
    source_guard = min(Fraction(1), alpha_f + epsilon_f) if transition_robust else alpha_f
    if original < source_guard:
        return SolveResult(
            status=SolveStatus.INVALID_SOURCE,
            solver="FixedBandNR",
            target=Region.NR.value,
            objective_value=None,
            touched_issue_count=0,
            plan=[],
            original_degree=original,
            post_degree=None,
            original_region=original_region,
            post_region=None,
            runtime_seconds=perf_counter() - started,
            guarantee="exact",
            message=f"source degree {original} is below required CR guard {source_guard}",
        )
    if lower >= upper:
        return SolveResult(
            status=SolveStatus.INFEASIBLE,
            solver="FixedBandNR",
            target=Region.NR.value,
            objective_value=None,
            touched_issue_count=0,
            plan=[],
            original_degree=original,
            post_degree=None,
            original_region=original_region,
            post_region=None,
            runtime_seconds=perf_counter() - started,
            guarantee="exact",
            message="the effective neutrality interval is empty",
        )

    weights = exact_rational_weights(pair.weights)
    W = sum(weights, Fraction(0))
    omega = upper - lower
    thresh = omega * W
    allowed = tuple(sorted(set(int(v) for v in allowed_mod_ratings)))
    m = len(pair.issue_ids)
    d2_cur = [int(v) for v in pair.doubled_distances]

    witnesses = [
        reachable_modification_witnesses(
            int(pair.attitudes_a[t]), int(pair.attitudes_b[t]), allowed_ratings=allowed
        )
        for t in range(m)
    ]
    heavy_idx = [t for t in range(m) if weights[t] >= thresh]
    light_idx = [t for t in range(m) if weights[t] < thresh]

    # Fast exact O(m) delegation under equal weights when UnitModNR applies (avoids narrow-band branching).
    if len(set(weights)) == 1 and (
        allowed == (-1, 0, 1)
        or (
            allowed == (-1, 1)
            and all(int(x) != 0 for x in pair.attitudes_a)
            and all(int(x) != 0 for x in pair.attitudes_b)
        )
    ):
        um = solve_unit_mod_nr(
            pair,
            beta=beta_f,
            alpha=alpha_f,
            epsilon=epsilon_f,
            transition_robust=transition_robust,
            allowed_mod_ratings=allowed,
            mod_cost_mode=mod_cost_mode,
        )
        return SolveResult(
            status=um.status,
            solver="FixedBandNR",
            target=um.target,
            objective_value=um.objective_value,
            touched_issue_count=um.touched_issue_count,
            plan=um.plan,
            original_degree=um.original_degree,
            post_degree=um.post_degree,
            original_region=um.original_region,
            post_region=um.post_region,
            runtime_seconds=perf_counter() - started,
            guarantee=um.guarantee,
            message=um.message,
            details={**um.details, "n_heavy": len(heavy_idx), "n_light": len(light_idx), "delegated": "UnitModNR"},
            validation=um.validation,
        )

    use_mag_tokens = mod_cost_mode == "magnitude" and allowed == (-1, 0, 1)
    if mod_cost_mode == "magnitude" and not use_mag_tokens:
        # Under restricted non-ternary rating sets (e.g. binary {-1,+1}), each non-keep move on light issues has constant cost 2.
        pass

    dec_items: list[tuple[Fraction, int, int]] = []
    inc_items: list[tuple[Fraction, int, int]] = []
    for t in light_idx:
        cur = d2_cur[t]
        best_lo = min([cur] + list(witnesses[t].keys()))
        if best_lo < cur:
            if use_mag_tokens:
                for step_idx in range(1, cur - best_lo + 1):
                    dec_items.append((weights[t] * Fraction(1, 2), t, cur - step_idx))
            else:
                dec_items.append((weights[t] * Fraction(cur - best_lo, 2), t, best_lo))
        best_hi = max([cur] + list(witnesses[t].keys()))
        if best_hi > cur:
            if use_mag_tokens:
                for step_idx in range(1, best_hi - cur + 1):
                    inc_items.append((weights[t] * Fraction(1, 2), t, cur + step_idx))
            else:
                inc_items.append((weights[t] * Fraction(best_hi - cur, 2), t, best_hi))
    dec_items.sort(key=lambda x: (x[0], -x[1], x[2]), reverse=True)
    inc_items.sort(key=lambda x: (x[0], -x[1], -x[2]), reverse=True)
    dec_pref = [Fraction(0)]
    for v, _, _ in dec_items:
        dec_pref.append(dec_pref[-1] + v)
    inc_pref = [Fraction(0)]
    for v, _, _ in inc_items:
        inc_pref.append(inc_pref[-1] + v)

    light_base = sum((weights[t] * Fraction(d2_cur[t], 2) for t in light_idx), Fraction(0))
    lo_bound, hi_bound = lower * W, upper * W

    light_unit_cost = (
        2
        if (mod_cost_mode == "magnitude" and not use_mag_tokens)
        else 1
    )

    heavy_menus = []
    for t in heavy_idx:
        opts = [(weights[t] * Fraction(d2_cur[t], 2), 0, None)]
        for d2_new in sorted(witnesses[t].keys()):
            w_meta = witnesses[t][d2_new]
            h_cost = (
                abs(int(w_meta["new_rating"]) - int(w_meta["old_rating"]))
                if mod_cost_mode == "magnitude"
                else 1
            )
            opts.append((weights[t] * Fraction(d2_new, 2), h_cost, d2_new))
        heavy_menus.append(opts)

    best_cost: int | None = None
    best_choice: tuple[tuple, str, int] | None = None
    n_heavy = len(heavy_idx)
    chosen_buf: list[tuple[Fraction, int, int | None] | None] = [None] * n_heavy
    states_visited = 0

    def _eval_leaf(cur_sum: Fraction, cur_cost: int, combo_tuple: tuple) -> None:
        nonlocal best_cost, best_choice
        n_base = cur_sum + light_base
        if lo_bound < n_base < hi_bound:
            cand, mode, k_l = cur_cost, "none", 0
        elif n_base >= hi_bound:
            need = n_base - hi_bound
            if dec_pref[-1] <= need:
                return
            k_l = bisect_right(dec_pref, need)
            cand, mode = cur_cost + light_unit_cost * k_l, "dec"
        else:
            need = lo_bound - n_base
            if inc_pref[-1] <= need:
                return
            k_l = bisect_right(inc_pref, need)
            cand, mode = cur_cost + light_unit_cost * k_l, "inc"
        if best_cost is None or cand < best_cost:
            best_cost = cand
            best_choice = (combo_tuple, mode, k_l)

    if n_heavy == 0:
        _eval_leaf(Fraction(0), 0, ())
    else:
        # Explicit iterative DFS stack (avoids Python RecursionError on deep narrow-band inputs).
        stack: list[list] = [[0, Fraction(0), 0, 0]]
        while stack:
            frame = stack[-1]
            pos, cur_sum, cur_cost, opt_i = frame
            opts = heavy_menus[pos]
            if opt_i >= len(opts):
                stack.pop()
                continue
            frame[3] = opt_i + 1
            opt = opts[opt_i]
            next_cost = cur_cost + opt[1]
            if best_cost is not None and next_cost >= best_cost:
                continue
            states_visited += 1
            if states_visited > max_heavy_states:
                return SolveResult(
                    status=SolveStatus.RESOURCE_LIMIT,
                    solver="FixedBandNR",
                    target=Region.NR.value,
                    objective_value=None,
                    touched_issue_count=0,
                    plan=[],
                    original_degree=original,
                    post_degree=None,
                    original_region=original_region,
                    post_region=None,
                    runtime_seconds=perf_counter() - started,
                    guarantee="exact-if-within-limit",
                    message=f"heavy-issue search exceeded max_heavy_states={max_heavy_states}",
                    details={"n_heavy": n_heavy, "n_light": len(light_idx), "heavy_states": states_visited},
                )
            chosen_buf[pos] = opt
            next_sum = cur_sum + opt[0]
            if pos + 1 == n_heavy:
                _eval_leaf(next_sum, next_cost, tuple(chosen_buf))
            else:
                stack.append([pos + 1, next_sum, next_cost, 0])

    if best_choice is None or best_cost is None:
        return SolveResult(
            status=SolveStatus.INFEASIBLE,
            solver="FixedBandNR",
            target=Region.NR.value,
            objective_value=None,
            touched_issue_count=0,
            plan=[],
            original_degree=original,
            post_degree=None,
            original_region=original_region,
            post_region=None,
            runtime_seconds=perf_counter() - started,
            guarantee="exact",
            message="no modification plan enters the neutrality interval",
            details={
                "n_heavy": n_heavy,
                "n_light": len(light_idx),
                "heavy_states": states_visited,
                "omega": str(omega),
            },
        )

    combo, mode, k_l = best_choice
    chosen_map: dict[int, int] = {}
    for t, (_, _, d2_new) in zip(heavy_idx, combo):
        if d2_new is not None:
            chosen_map[t] = d2_new
    if mode == "dec":
        for _, t, d2_new in dec_items[:k_l]:
            chosen_map[t] = d2_new
    elif mode == "inc":
        for _, t, d2_new in inc_items[:k_l]:
            chosen_map[t] = d2_new

    plan: list[PlanAction] = []
    post_num = Fraction(0)
    for t in range(m):
        d2_use = chosen_map.get(t, d2_cur[t])
        post_num += weights[t] * Fraction(d2_use, 2)
        if t in chosen_map:
            w_meta = witnesses[t][d2_use]
            act_cost = (
                Fraction(abs(int(w_meta["new_rating"]) - int(w_meta["old_rating"])))
                if mod_cost_mode == "magnitude"
                else Fraction(1)
            )
            plan.append(
                PlanAction(
                    issue_index=t,
                    issue_id=pair.issue_ids[t],
                    action_id=f"mod_d{d2_use}",
                    kind="mod",
                    post_weight=1,
                    post_n2=d2_use,
                    cost=act_cost,
                    metadata=w_meta,
                )
            )
    post_degree = post_num / W
    if not (lower < post_degree < upper):
        raise RuntimeError("FixedBandNR produced a degree outside the neutrality band")
    obj_val = sum((act.cost for act in plan), Fraction(0))
    return SolveResult(
        status=SolveStatus.OPTIMAL,
        solver="FixedBandNR",
        target=Region.NR.value,
        objective_value=obj_val,
        touched_issue_count=len(plan),
        plan=plan,
        original_degree=original,
        post_degree=post_degree,
        original_region=original_region,
        post_region=classify_degree(post_degree, beta_f, alpha_f),
        runtime_seconds=perf_counter() - started,
        guarantee="exact",
        details={
            "n_heavy": n_heavy,
            "n_light": len(light_idx),
            "heavy_states": states_visited,
            "omega": str(omega),
        },
        validation={"valid": True, "robust_target_satisfied": True},
    )
