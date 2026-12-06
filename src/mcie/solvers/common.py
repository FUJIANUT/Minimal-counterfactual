"""Shared action compilation, result schema, and independent validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from fractions import Fraction
import json
from typing import Any, Mapping, Sequence

import numpy as np

from ..model import (
    PairInstance,
    Region,
    as_fraction,
    classify_degree,
    degree_from_integer_state,
    exact_rational_weights,
    integerize_weights,
    validate_thresholds,
)


class SolveStatus(str, Enum):
    OPTIMAL = "OPTIMAL"
    APPROX_FEASIBLE = "APPROX_FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    FEASIBLE_TIMEOUT = "FEASIBLE_TIMEOUT"
    RESOURCE_LIMIT = "RESOURCE_LIMIT"
    MODEL_ERROR = "MODEL_ERROR"
    INVALID_SOURCE = "INVALID_SOURCE"
    UNSUPPORTED = "UNSUPPORTED"
    ERROR = "ERROR"

    @property
    def is_feasible(self) -> bool:
        return self in (
            SolveStatus.OPTIMAL,
            SolveStatus.APPROX_FEASIBLE,
            SolveStatus.FEASIBLE_TIMEOUT,
        )


@dataclass(frozen=True)
class PairOption:
    issue_index: int
    issue_id: str
    action_id: str
    kind: str
    post_weight: int | Fraction
    post_n2: int | Fraction
    cost: Fraction
    touched: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def retains_positive_weight(self) -> bool:
        return self.post_weight > 0


@dataclass(frozen=True)
class PlanAction:
    issue_index: int
    issue_id: str
    action_id: str
    kind: str
    post_weight: int | Fraction
    post_n2: int | Fraction
    cost: Fraction
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_option(cls, option: PairOption) -> "PlanAction":
        return cls(
            issue_index=option.issue_index,
            issue_id=option.issue_id,
            action_id=option.action_id,
            kind=option.kind,
            post_weight=option.post_weight,
            post_n2=option.post_n2,
            cost=option.cost,
            metadata=option.metadata,
        )


@dataclass
class SolveResult:
    status: SolveStatus
    solver: str
    target: str
    objective_value: Fraction | None
    touched_issue_count: int
    plan: list[PlanAction]
    original_degree: Fraction
    post_degree: Fraction | None
    original_region: Region
    post_region: Region | None
    runtime_seconds: float
    guarantee: str
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, Fraction):
                return f"{value.numerator}/{value.denominator}"
            if isinstance(value, Enum):
                return value.value
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, dict):
                return {key: convert(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [convert(item) for item in value]
            return value

        return convert(asdict(self))

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def reachable_modification_witnesses(
    attitude_a: int,
    attitude_b: int,
    *,
    allowed_ratings: Sequence[int] = (-1, 0, 1),
) -> dict[int, dict[str, int | str]]:
    """Choose one deterministic concrete cell update for each reachable distance."""
    attitude_a, attitude_b = int(attitude_a), int(attitude_b)
    allowed = tuple(int(v) for v in allowed_ratings)
    for value in allowed:
        if value not in (-1, 0, 1):
            raise ValueError(f"allowed rating must be in (-1, 0, 1); got {value}")
    candidates: dict[int, list[tuple[int, int, str, int, int]]] = {}
    for replacement in allowed:
        if replacement != attitude_a:
            d2 = abs(replacement - attitude_b)
            candidates.setdefault(d2, []).append(
                (abs(replacement - attitude_a), 0, "a", attitude_a, replacement)
            )
        if replacement != attitude_b:
            d2 = abs(attitude_a - replacement)
            candidates.setdefault(d2, []).append(
                (abs(replacement - attitude_b), 1, "b", attitude_b, replacement)
            )
    witnesses: dict[int, dict[str, int | str]] = {}
    for d2, options in candidates.items():
        _, _, side, old_rating, new_rating = min(options)
        witnesses[d2] = {
            "changed_side": side,
            "old_rating": old_rating,
            "new_rating": new_rating,
            "post_doubled_distance": d2,
        }
    return witnesses


def reachable_doubled_distances(
    attitude_a: int,
    attitude_b: int,
    *,
    allowed_ratings: Sequence[int] = (-1, 0, 1),
) -> tuple[int, ...]:
    return tuple(
        sorted(
            reachable_modification_witnesses(
                attitude_a, attitude_b, allowed_ratings=allowed_ratings
            )
        )
    )


def build_pair_options(
    pair: PairInstance,
    *,
    operators: Sequence[str] = ("mod", "del"),
    full_mod_menu: bool = True,
    costs: Mapping[str, Fraction | int | float | str] | None = None,
    issue_costs: Sequence[Fraction | int | float | str] | None = None,
    max_scaled_weight: int = 2_000_000,
    scale_weights: bool = True,
    allowed_mod_ratings: Sequence[int] = (-1, 0, 1),
    mod_cost_mode: str = "unit",
    locked_issues: Sequence[int] = (),
) -> tuple[list[list[PairOption]], np.ndarray | tuple[Fraction, ...]]:
    """Compile independent per-issue actions to exact contributions.

    ``issue_costs``, when given, overrides the base cost of every non-keep action on
    issue ``i`` with ``issue_costs[i]``. ``mod_cost_mode='magnitude'`` multiplies a
    modification's base cost by ``|new_rating - old_rating| in {1, 2}``.
    ``locked_issues`` restricts listed 0-based issue indices to ``keep`` only.
    """
    operator_set = {str(operator).lower() for operator in operators}
    unknown = operator_set - {"mod", "del", "rew", "rew_half", "rew_double"}
    if unknown:
        raise ValueError(f"unknown operators: {sorted(unknown)}")
    if mod_cost_mode not in {"unit", "magnitude"}:
        raise ValueError("mod_cost_mode must be 'unit' or 'magnitude'")
    locked_set = {int(idx) for idx in locked_issues}
    costs = dict(costs or {})
    if issue_costs is not None and len(issue_costs) != len(pair.issue_ids):
        raise ValueError("issue_costs length must match the number of issues")
    if scale_weights:
        weights_seq: np.ndarray | tuple[Fraction, ...] = integerize_weights(
            pair.weights, max_total=max_scaled_weight
        )
        if "rew_half" in operator_set:
            # finite-level reweighting to half weight: double every integer weight so
            # that the half level stays integral (the conflict degree is scale-free)
            weights_seq = weights_seq * 2
    else:
        weights_seq = exact_rational_weights(pair.weights)

    kind_rank = {"keep": 0, "mod": 1, "del": 2, "rew": 3}
    menus: list[list[PairOption]] = []
    for index, (issue_id, attitude_a, attitude_b, weight, d2) in enumerate(
        zip(
            pair.issue_ids,
            pair.attitudes_a,
            pair.attitudes_b,
            weights_seq,
            pair.doubled_distances,
        )
    ):
        weight_i: int | Fraction = int(weight) if scale_weights else weight
        d2_i = int(d2)
        icost = as_fraction(issue_costs[index]) if issue_costs is not None else None

        def _cost(kind: str) -> Fraction:
            return icost if icost is not None else as_fraction(costs.get(kind, 1))

        raw_options = [
            PairOption(
                issue_index=index,
                issue_id=issue_id,
                action_id="keep",
                kind="keep",
                post_weight=weight_i,
                post_n2=weight_i * d2_i,
                cost=Fraction(0),
                touched=False,
            )
        ]
        if index in locked_set:
            menus.append(raw_options)
            continue
        if "mod" in operator_set:
            witnesses = reachable_modification_witnesses(
                int(attitude_a),
                int(attitude_b),
                allowed_ratings=allowed_mod_ratings,
            )
            if full_mod_menu or mod_cost_mode == "magnitude":
                reachable: tuple[int, ...] = tuple(sorted(witnesses))
            else:
                reachable = (0,) if 0 in witnesses else ()
            for post_d2 in reachable:
                if post_d2 == d2_i:
                    continue
                if post_d2 not in witnesses:
                    continue
                w_meta = witnesses[post_d2]
                mag = abs(int(w_meta["new_rating"]) - int(w_meta["old_rating"]))
                m_cost = _cost("mod") * (mag if mod_cost_mode == "magnitude" else 1)
                raw_options.append(
                    PairOption(
                        issue_index=index,
                        issue_id=issue_id,
                        action_id=f"mod_d{post_d2}",
                        kind="mod",
                        post_weight=weight_i,
                        post_n2=weight_i * post_d2,
                        cost=m_cost,
                        touched=True,
                        metadata=w_meta,
                    )
                )
        if "del" in operator_set:
            raw_options.append(
                PairOption(
                    issue_index=index,
                    issue_id=issue_id,
                    action_id="del",
                    kind="del",
                    post_weight=0,
                    post_n2=0,
                    cost=_cost("del"),
                    touched=True,
                )
            )
        if "rew" in operator_set:
            raw_options.append(
                PairOption(
                    issue_index=index,
                    issue_id=issue_id,
                    action_id="rew_0",
                    kind="rew",
                    post_weight=0,
                    post_n2=0,
                    cost=_cost("rew"),
                    touched=True,
                    metadata={"endpoint": True},
                )
            )
        if "rew_half" in operator_set:
            half = weight_i // 2 if scale_weights else weight_i / 2
            raw_options.append(
                PairOption(
                    issue_index=index,
                    issue_id=issue_id,
                    action_id="rew_half",
                    kind="rew",
                    post_weight=half,
                    post_n2=half * d2_i,
                    cost=icost if icost is not None else as_fraction(costs.get("rew_half", costs.get("rew", 1))),
                    touched=True,
                    metadata={"level": "1/2"},
                )
            )
        if "rew_double" in operator_set:
            dbl = weight_i * 2
            raw_options.append(
                PairOption(
                    issue_index=index,
                    issue_id=issue_id,
                    action_id="rew_double",
                    kind="rew",
                    post_weight=dbl,
                    post_n2=dbl * d2_i,
                    cost=icost if icost is not None else as_fraction(costs.get("rew_double", costs.get("rew", 1))),
                    touched=True,
                    metadata={"level": "2"},
                )
            )

        best_by_outcome: dict[tuple[Fraction, Fraction], PairOption] = {}
        for opt in raw_options:
            key = (Fraction(opt.post_weight), Fraction(opt.post_n2))
            prev = best_by_outcome.get(key)
            if prev is None or (
                opt.cost,
                kind_rank[opt.kind],
                opt.action_id,
            ) < (
                prev.cost,
                kind_rank[prev.kind],
                prev.action_id,
            ):
                best_by_outcome[key] = opt
        options = [best_by_outcome[(Fraction(raw_options[0].post_weight), Fraction(raw_options[0].post_n2))]]
        keep_key = (Fraction(raw_options[0].post_weight), Fraction(raw_options[0].post_n2))
        seen_keys = {keep_key}
        for opt in raw_options[1:]:
            key = (Fraction(opt.post_weight), Fraction(opt.post_n2))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            options.append(best_by_outcome[key])
        menus.append(options)
    return menus, weights_seq


def linear_score(option: PairOption, threshold: Fraction) -> int | Fraction:
    """Linearized excess contribution at one threshold."""
    threshold = as_fraction(threshold)
    return (
        threshold.denominator * option.post_n2
        - 2 * threshold.numerator * option.post_weight
    )


def evaluate_pair_selection(
    menus: Sequence[Sequence[PairOption]],
    selected_indices: Sequence[int],
    *,
    beta: Fraction | int | float | str,
    alpha: Fraction | int | float | str,
) -> dict[str, Any]:
    """Recompute a candidate from its selected actions, independently of a solver."""
    beta_f, alpha_f = validate_thresholds(beta, alpha)
    if len(menus) != len(selected_indices):
        raise ValueError("one selected option is required per issue")
    weight = Fraction(0)
    n2 = Fraction(0)
    cost = Fraction(0)
    touched = 0
    for menu, selected in zip(menus, selected_indices):
        option = menu[int(selected)]
        weight += option.post_weight
        n2 += option.post_n2
        cost += option.cost
        touched += int(option.touched)
    if weight <= 0:
        return {
            "valid": False,
            "reason": "empty agenda",
            "weight": weight,
            "n2": n2,
            "cost": cost,
            "touched": touched,
        }
    degree = n2 / (2 * weight)
    return {
        "valid": True,
        "weight": weight,
        "n2": n2,
        "degree": degree,
        "region": classify_degree(degree, beta_f, alpha_f),
        "cost": cost,
        "touched": touched,
    }


def plan_from_selection(
    menus: Sequence[Sequence[PairOption]], selected_indices: Sequence[int]
) -> list[PlanAction]:
    return [
        PlanAction.from_option(menu[int(selected)])
        for menu, selected in zip(menus, selected_indices)
        if menu[int(selected)].touched
    ]
