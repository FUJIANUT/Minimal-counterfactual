"""Additional analyses for the revision (plan section E: E1, E3, E4, E6, E7, E8, E9).

All on the mask tables with the quantile thresholds (lower quantile 1/3, upper 9/10)
unless stated otherwise; unit costs and the modification menu unless stated otherwise.

E1  Plan structure on the side-effect sample (seed 23; 146 UNGA and 149 UCI pairs) and on
    the running pair Nicaragua-United States under the mask and the neutral policies:
    agenda size, issue counts by doubled distance, alliance and neutrality optima,
    post-degrees, exact uniqueness and forced issues of the minimum alliance support,
    number of minimum supports, deletion structure (|I+|, |I-|, slack, necessary deletion
    issues of Corollary 14), and the nominal transition-robustness radius.
E3  Action-menu ablation on the heuristic-comparison sample (seed 17; 38 UNGA, 40 UCI pairs):
    menus mod, del, rew_half, mod+del, mod+rew_half, del+rew_half; alliance by GreedyFlip,
    neutrality by the pair ILP (GridDP cross-check for the modification menu).
E4  Robustness cost on the same 38 + 40 pairs: Robust-GreedyFlip at
    eps in {0, 1/100, 1/50, 1/20, 1/10}.
E6  Side assignment on the 146 + 149 pairs: bystander region changes of the default
    (one-sided) optimal plan and of the balanced assignment on the same support.
E7  Cost-draw replication on the 38 + 40 pairs: 20 seeded draws of independent per-issue
    costs uniform on {1,...,5}; exact Cost-DP versus conflict-score ranking and the
    cost-ratio rule.
E8  Pairs whose region differs between exact rational and float evaluation.
E9  Degree distributions of all pairs and of the sampled target pairs.
Outputs: results/revision_extras.json, results/degree_distribution.json
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
import zlib
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

import numpy as np

from mcie import baselines as B
from mcie import thresholds as T
from mcie.model import Region, SituationTable, classify_degree, integerize_weights
from mcie.solvers import solve_cost_dp, solve_greedy_flip, solve_grid_dp, solve_pair_ilp

import run_baselines as RB
import run_extended as RE
import run_structure as RS

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results"
EPS = [Fraction(0), Fraction(1, 100), Fraction(1, 50), Fraction(1, 20), Fraction(1, 10)]
MENUS = [("mod",), ("del",), ("rew_half",), ("mod", "del"), ("mod", "rew_half"), ("del", "rew_half")]
DATASETS = [("unga", "unga_2020_2025_v5_mask", "unga_2020_2025_v5_neutral"),
            ("uci", "uci_1984_mask", "uci_1984_neutral")]


def quart(xs):
    xs = sorted(xs)
    if not xs:
        return None
    n = len(xs)

    def at(p):
        k = (n - 1) * p
        lo, hi = int(k), min(int(k) + 1, n - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
    return {"n": n, "min": round(xs[0], 4), "q1": round(at(0.25), 4), "median": round(at(0.5), 4),
            "q3": round(at(0.75), 4), "max": round(xs[-1], 4), "mean": round(sum(xs) / n, 4)}


def thresholds_for(st, policy):
    degs = T.exact_pairwise_degrees(st, missing_policy=policy, skip_empty_pairs=True)
    q = T.quantile_thresholds(degs, lower_quantile="1/3", upper_quantile="9/10")
    return q.beta, q.alpha, degs


def deletion_structure(pair, beta):
    bw = integerize_weights(pair.weights)
    d2 = pair.doubled_distances
    v = [Fraction(int(bw[t]) * int(d2[t]), 2) - beta * int(bw[t]) for t in range(len(pair.issue_ids))]
    plus = [x for x in v if x > 0]
    minus = [x for x in v if x <= 0]
    lam = -sum(minus) if minus else Fraction(0)
    necessary = sum(1 for x in plus if x > lam) if minus else None
    return {"I_plus": len(plus), "I_minus": len(minus), "slack": float(lam),
            "deletion_explanation_exists": bool(minus),
            "necessary_deletion": necessary,
            "necessary_deletion_frac": (necessary / len(plus)) if (minus and plus) else None}


def e1_pair(pair, beta, alpha):
    rec = RS.structure(pair, beta, alpha)
    d2 = pair.doubled_distances
    rec["n_d2"] = {str(k): int((d2 == k).sum()) for k in (0, 1, 2)}
    gd = solve_grid_dp(pair, beta=beta, alpha=alpha, operators=("mod",), max_states=2_000_000)
    il = solve_pair_ilp(pair, target="NR", beta=beta, alpha=alpha, operators=("mod",))
    rec["k_NR"] = int(gd.objective_value) if gd.status.value == "OPTIMAL" else gd.status.value
    rec["k_NR_ilp"] = int(il.objective_value) if il.status.value == "OPTIMAL" else il.status.value
    rec["D_post_NR"] = float(gd.post_degree) if gd.post_degree is not None else None
    rec["frac_touched_NR"] = (rec["k_NR"] / rec["m"]) if isinstance(rec["k_NR"], int) else None
    rec.update(deletion_structure(pair, beta))
    rec.pop("robust_k", None)
    return rec


def e1_summary(rows):
    ok = [r for r in rows if "k_star" in r]
    out = {"n_pairs": len(rows), "n_ar_optimal": len(ok),
           "m": quart([r["m"] for r in ok]),
           "share_AR": quart([r["frac_touched"] for r in ok]),
           "share_NR": quart([r["frac_touched_NR"] for r in ok if r["frac_touched_NR"] is not None]),
           "k_AR": quart([r["k_star"] for r in ok]),
           "k_NR": quart([r["k_NR"] for r in ok if isinstance(r["k_NR"], int)]),
           "nr_gridDP_ilp_agree": sum(1 for r in ok if r["k_NR"] == r["k_NR_ilp"]),
           "unique_min_support": sum(1 for r in ok if r["unique_support"]),
           "log10_n_min_supports": quart([r["log10_n_min_supports"] for r in ok if r["log10_n_min_supports"] is not None]),
           "forced_share_of_k": quart([r["core_frac_of_k"] for r in ok]),
           "pairs_with_no_forced_issue": sum(1 for r in ok if r["necessary_core"] == 0),
           "pairs_I_minus_empty": sum(1 for r in ok if not r["deletion_explanation_exists"]),
           "necessary_deletion_frac": quart([r["necessary_deletion_frac"] for r in ok if r["necessary_deletion_frac"] is not None]),
           "radius_transition": quart([r["radius_transition"] for r in ok]),
           "radius_zero": sum(1 for r in ok if r["radius_transition"] == 0),
           "on_boundary": sum(1 for r in ok if r["on_boundary"]),
           "share_d2": {k: quart([r["n_d2"][k] / r["m"] for r in ok]) for k in ("0", "1", "2")}}
    return out


def kinds(plan):
    return sorted({a.kind for a in plan})


def e3(st, policy, beta, alpha, pairs):
    rows = []
    for a, b in pairs:
        pair = st.pair(a, b, missing_policy=policy)
        ds = deletion_structure(pair, beta)
        rec = {"a": a, "b": b, "m": len(pair.issue_ids), "I_minus": ds["I_minus"], "menus": {}}
        for menu in MENUS:
            key = "+".join(menu)
            ar = solve_greedy_flip(pair, beta=beta, alpha=alpha, operators=menu)
            nr = solve_pair_ilp(pair, target="NR", beta=beta, alpha=alpha, operators=menu)
            entry = {"AR": ar.status.value, "AR_k": int(ar.objective_value) if ar.status.value == "OPTIMAL" else None,
                     "AR_kinds": kinds(ar.plan) if ar.status.value == "OPTIMAL" else [],
                     "NR": nr.status.value, "NR_k": int(nr.objective_value) if nr.status.value == "OPTIMAL" else None,
                     "NR_kinds": kinds(nr.plan) if nr.status.value == "OPTIMAL" else []}
            if ar.status.value == "INFEASIBLE":
                # retention-caused iff the best per-issue gains reach the demand when the
                # nonempty-agenda condition is ignored
                menus_opts, _ = __import__("mcie.solvers.common", fromlist=["build_pair_options"]).build_pair_options(
                    pair, operators=menu, full_mod_menu=True)
                demand = sum(Fraction(o[0].post_n2, 2) - beta * o[0].post_weight for o in menus_opts)
                best = sum(max(Fraction(o[0].post_n2 - x.post_n2, 2) - beta * (o[0].post_weight - x.post_weight)
                               for x in o) for o in menus_opts)
                entry["AR_infeasible_reason"] = "retention" if best >= demand else "insufficient_gain"
            if menu == ("mod",):
                gd = solve_grid_dp(pair, beta=beta, alpha=alpha, operators=menu, max_states=2_000_000)
                entry["NR_griddp_k"] = int(gd.objective_value) if gd.status.value == "OPTIMAL" else gd.status.value
            rec["menus"][key] = entry
        rows.append(rec)
        print("  E3", a, b, {k: (v["AR_k"], v["NR_k"]) for k, v in rec["menus"].items()}, flush=True)
    summ = {}
    for menu in MENUS:
        key = "+".join(menu)
        s = {}
        for tgt in ("AR", "NR"):
            feas = [r for r in rows if r["menus"][key][tgt] == "OPTIMAL"]
            base = [r for r in feas if r["menus"]["mod"][tgt] == "OPTIMAL"]
            s[tgt] = {"feasible": len(feas), "infeasible": sum(1 for r in rows if r["menus"][key][tgt] == "INFEASIBLE"),
                      "other_status": sum(1 for r in rows if r["menus"][key][tgt] not in ("OPTIMAL", "INFEASIBLE")),
                      "optimum": quart([r["menus"][key][f"{tgt}_k"] for r in feas]),
                      "ratio_to_mod": quart([r["menus"][key][f"{tgt}_k"] / r["menus"]["mod"][f"{tgt}_k"] for r in base]),
                      "plans_using": dict(Counter(k for r in feas for k in r["menus"][key][f"{tgt}_kinds"]))}
            if tgt == "AR":
                s[tgt]["infeasible_retention"] = sum(1 for r in rows if r["menus"][key].get("AR_infeasible_reason") == "retention")
        summ[key] = s
    summ["NR_griddp_equals_ilp_mod"] = sum(1 for r in rows if r["menus"]["mod"].get("NR_griddp_k") == r["menus"]["mod"]["NR_k"])
    return rows, summ


def e4(st, policy, beta, alpha, pairs):
    rows = []
    for a, b in pairs:
        pair = st.pair(a, b, missing_policy=policy)
        rec = {"a": a, "b": b}
        k0 = None
        for eps in EPS:
            r = solve_greedy_flip(pair, beta=beta, alpha=alpha, operators=("mod",), epsilon=eps, transition_robust=True)
            rec[str(eps)] = int(r.objective_value) if r.status.value == "OPTIMAL" else r.status.value
            if eps == 0 and r.status.value == "OPTIMAL":
                k0 = int(r.objective_value)
                D0, Dp = pair.exact_degree(), r.post_degree
                rho_src = Fraction(1) if D0 == 1 else D0 - alpha
                rho_post = Fraction(1) if Dp == 0 else beta - Dp
                rec["radius_transition"] = float(min(rho_src, rho_post))
        rec["k0"] = k0
        rows.append(rec)
    summ = {"n_pairs": len(rows), "radius_transition": quart([r["radius_transition"] for r in rows if "radius_transition" in r]),
            "radius_zero": sum(1 for r in rows if r.get("radius_transition") == 0), "per_eps": {}}
    for eps in EPS[1:]:
        e = str(eps)
        st_counts = Counter(r[e] if isinstance(r[e], str) else "OPTIMAL" for r in rows)
        inc = [r[e] - r["k0"] for r in rows if isinstance(r[e], int) and r["k0"]]
        rel = [(r[e] - r["k0"]) / r["k0"] for r in rows if isinstance(r[e], int) and r["k0"]]
        summ["per_eps"][e] = {"status_counts": dict(st_counts), "extra_changes": quart(inc), "relative_extra": quart(rel)}
    return rows, summ


def apply_plan(ratings, assignments):
    changed = ratings.copy()
    for agent, issue, new in assignments:
        changed[agent, issue] = new
    return changed


def side_effects(st, weights, ia, ib, changed, beta, alpha):
    moved, usable = 0, 0
    for j in range(st.n_agents):
        if j in (ia, ib):
            continue
        for k in (ia, ib):
            before = RE.region_of(st.ratings, weights, st.observed, k, j, beta, alpha)
            after = RE.region_of(changed, weights, st.observed, k, j, beta, alpha)
            if before is None or after is None:
                continue
            usable += 1
            moved += int(before != after)
    return moved, usable


def e6(st, policy, beta, alpha, pairs):
    weights = integerize_weights(st.weights)
    ids = st.agent_ids
    rows = []
    for a, b in pairs:
        ia, ib = ids.index(a), ids.index(b)
        pair = st.pair(a, b, missing_policy=policy)
        gf = solve_greedy_flip(pair, beta=beta, alpha=alpha, operators=("mod",))
        if gf.status.value != "OPTIMAL":
            continue
        default, balanced, sides_d, sides_b = [], [], Counter(), Counter()
        toggle = 0
        for act in gf.plan:
            src = int(pair.source_issue_indices[act.issue_index])
            side = act.metadata.get("changed_side")
            default.append((ia if side == "a" else ib, src, int(act.metadata.get("new_rating"))))
            sides_d[side] += 1
            ra, rb = int(pair.attitudes_a[act.issue_index]), int(pair.attitudes_b[act.issue_index])
            if toggle % 2 == 0:
                balanced.append((ia, src, rb)); sides_b["a"] += 1
            else:
                balanced.append((ib, src, ra)); sides_b["b"] += 1
            toggle += 1
        md, ud = side_effects(st, weights, ia, ib, apply_plan(st.ratings, default), beta, alpha)
        mb, ub = side_effects(st, weights, ia, ib, apply_plan(st.ratings, balanced), beta, alpha)
        rows.append({"a": a, "b": b, "k": int(gf.objective_value),
                     "default_moved": md, "default_usable": ud, "default_imbalance": B.concession_imbalance(sides_d),
                     "balanced_moved": mb, "balanced_usable": ub, "balanced_imbalance": B.concession_imbalance(sides_b)})
    def summ(prefix):
        return {"moved": quart([r[f"{prefix}_moved"] for r in rows]),
                "fraction_of_incident": quart([r[f"{prefix}_moved"] / r[f"{prefix}_usable"] for r in rows if r[f"{prefix}_usable"]]),
                "zero_effect": sum(1 for r in rows if r[f"{prefix}_moved"] == 0),
                "imbalance": quart([r[f"{prefix}_imbalance"] for r in rows])}
    return rows, {"n_pairs": len(rows), "default": summ("default"), "balanced": summ("balanced"),
                  "balanced_fewer": sum(1 for r in rows if r["balanced_moved"] < r["default_moved"]),
                  "balanced_more": sum(1 for r in rows if r["balanced_moved"] > r["default_moved"])}


def e7(st, policy, beta, alpha, pairs, n_draws=20):
    per_draw = []
    for s in range(n_draws):
        ratios_csr, ratios_zh = [], []
        for a, b in pairs:
            pair = st.pair(a, b, missing_policy=policy)
            rng = random.Random(10_000 * (s + 1) + zlib.crc32(f"{a}|{b}".encode()) % 9973)
            ic = [Fraction(rng.randint(1, 5)) for _ in pair.issue_ids]
            dp = solve_cost_dp(pair, beta=beta, alpha=alpha, operators=("mod",), issue_costs=ic)
            if dp.status.value != "OPTIMAL":
                continue
            csr = B.conflict_score_ranking(pair, beta=beta, alpha=alpha, target="AR", issue_costs=ic)
            zh = B.zhai_cost_ratio(pair, beta=beta, alpha=alpha, target="AR", issue_costs=ic)
            if csr.reached:
                ratios_csr.append(float(csr.cost / dp.objective_value))
            if zh.reached:
                ratios_zh.append(float(zh.cost / dp.objective_value))
        per_draw.append({"draw": s, "csr_mean": sum(ratios_csr) / len(ratios_csr), "csr_max": max(ratios_csr),
                         "ratio_mean": sum(ratios_zh) / len(ratios_zh), "ratio_max": max(ratios_zh),
                         "n": len(ratios_csr)})
        print("  E7 draw", s, per_draw[-1], flush=True)
    def ms(key):
        xs = [d[key] for d in per_draw]
        mu = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
        return {"mean": round(mu, 4), "sd": round(sd, 4), "min": round(min(xs), 4), "max": round(max(xs), 4)}
    return per_draw, {"n_draws": n_draws, "conflict_score_ranking_mean_ratio": ms("csr_mean"),
                      "conflict_score_ranking_max_ratio": ms("csr_max"), "cost_ratio_rule_mean_ratio": ms("ratio_mean"),
                      "cost_ratio_rule_max_ratio": ms("ratio_max")}


def e8_e9(st, policy, beta, alpha):
    ids = list(st.agent_ids)
    weights = integerize_weights(st.weights)
    fb, fa = float(beta), float(alpha)
    exact_vals, mism, n = Counter(), 0, 0
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            try:
                pair = st.pair(a, b, missing_policy=policy)
            except ValueError:
                continue
            n += 1
            d = pair.exact_degree()
            exact_vals[d] += 1
            df = float(np.dot(pair.weights.astype(float), np.abs(pair.attitudes_a.astype(float) - pair.attitudes_b) / 2.0)
                       / pair.weights.astype(float).sum())
            r_exact = classify_degree(d, beta, alpha)
            r_float = Region.AR if df <= fb else (Region.CR if df >= fa else Region.NR)
            mism += int(r_exact != r_float)
    hist = sorted(exact_vals.items())
    return {"n_pairs": n, "float_mismatch": mism}, {"n_pairs": n, "values": [f"{v.numerator}/{v.denominator}" for v, _ in hist],
                                                     "counts": [c for _, c in hist]}


def main():
    t0 = time.time()
    report, degdist = {"note": __doc__.strip().splitlines()[0]}, {}
    for ds, mask_name, neutral_name in DATASETS:
        st = SituationTable.load(PROC / mask_name)
        beta, alpha, _ = thresholds_for(st, "exclude")
        rep = {"thresholds": {"beta": str(beta), "alpha": str(alpha)}}
        e2_pairs = RE.sample_cr(st, alpha, "exclude", n_strata=75, n_random=75, seed=23)
        cr = RB.cr_pairs(st, alpha, "exclude")
        base_pairs = [(a, b) for a, b, _, _ in RB.sample_pairs(cr, n_strata=20, n_random=20, seed=17)]
        print("==", ds, beta, alpha, len(e2_pairs), len(base_pairs), flush=True)
        # E1
        rows = []
        for a, b in e2_pairs:
            r = e1_pair(st.pair(a, b, missing_policy="exclude"), beta, alpha)
            r.update({"a": a, "b": b})
            rows.append(r)
        rep["E1"] = {"summary": e1_summary(rows), "rows": rows}
        print("  E1", json.dumps(rep["E1"]["summary"])[:600], flush=True)
        if ds == "unga":
            run = {}
            stn = SituationTable.load(PROC / neutral_name)
            bn, an, _ = thresholds_for(stn, "error")
            for label, table, pol, bb, aa in (("mask", st, "exclude", beta, alpha), ("neutral", stn, "error", bn, an)):
                r = e1_pair(table.pair("NIC", "USA", missing_policy=pol), bb, aa)
                r["thresholds"] = {"beta": str(bb), "alpha": str(aa)}
                run[label] = r
            rep["E1_running_pair"] = run
            print("  E1 running pair", json.dumps({k: {x: v[x] for x in ("m", "k_star", "k_NR", "D_post", "unique_support", "necessary_core", "log10_n_min_supports", "radius_transition")} for k, v in run.items()}), flush=True)
        # E3
        rows3, s3 = e3(st, "exclude", beta, alpha, base_pairs)
        rep["E3"] = {"summary": s3, "rows": rows3}
        # E4
        rows4, s4 = e4(st, "exclude", beta, alpha, base_pairs)
        rep["E4"] = {"summary": s4, "rows": rows4}
        print("  E4", json.dumps(s4)[:600], flush=True)
        # E6
        rows6, s6 = e6(st, "exclude", beta, alpha, e2_pairs)
        rep["E6"] = {"summary": s6, "rows": rows6}
        print("  E6", json.dumps(s6)[:600], flush=True)
        # E7
        draws, s7 = e7(st, "exclude", beta, alpha, base_pairs)
        rep["E7"] = {"summary": s7, "per_draw": draws}
        # E8 / E9
        s8, hist = e8_e9(st, "exclude", beta, alpha)
        rep["E8"] = s8
        degdist[ds] = {"thresholds": rep["thresholds"], "all_pairs": hist,
                       "sample_baseline": [str(st.pair(a, b, missing_policy="exclude").exact_degree()) for a, b in base_pairs],
                       "sample_e2": [str(st.pair(a, b, missing_policy="exclude").exact_degree()) for a, b in e2_pairs]}
        print("  E8", s8, flush=True)
        report[ds] = rep
        (OUT / "revision_extras.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        (OUT / "degree_distribution.json").write_text(json.dumps(degdist, ensure_ascii=False), encoding="utf-8")
    report["wall_seconds"] = round(time.time() - t0, 1)
    (OUT / "revision_extras.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", OUT / "revision_extras.json", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
