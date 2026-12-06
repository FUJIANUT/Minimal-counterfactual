"""Verification and timing items requested in the interim sign-off review.

V1  Dataset counts: rating and unobserved-entry counts of the processed tables.
V2  Repeated timings (10 repetitions per call) of the pair ILP, Cost-DP, and Cost-FPTAS
    (eta in {1/2, 1/4, 1/10, 1/20}) on the 38 UNGA and 40 UCI heuristic-comparison pairs with
    issue costs 1 + (7(t-1) mod 5): per-pair medians, then median and IQR across pairs.
V3  Regressions against exhaustive enumeration on random small instances (m = 2..5):
    GreedyFlip (alliance, unit costs) for the menus mod, del, mod+del, mod+rew_half, del+rew_half;
    GridDP (neutrality) for the same menus; Robust-GreedyFlip (transition-robust alliance) at
    eps in {1/20, 1/10, 1/5}; closed-form radii of Proposition radii checked at the radius and just
    beyond it. Thresholds are drawn at random from rationals with denominator 20.
V4  Pairs with k* = m (and with k* equal to the number of positive-gain issues) in the 146 + 149
    side-effect sample.
Output: results/revision_checks.json
"""

from __future__ import annotations

import itertools
import json
import random
import time
from fractions import Fraction
from pathlib import Path
from statistics import median

import numpy as np

from mcie import thresholds as T
from mcie.model import PairInstance, Region, SituationTable, classify_degree
from mcie.solvers import (solve_cost_dp, solve_cost_fptas, solve_greedy_flip, solve_grid_dp,
                          solve_pair_ilp)
from mcie.solvers.common import build_pair_options, evaluate_pair_selection

import run_baselines as RB

ROOT = Path(__file__).resolve().parent
PROC, OUT = ROOT / "data" / "processed", ROOT / "results"
EPS_FPTAS = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 10), Fraction(1, 20)]
MENUS = [("mod",), ("del",), ("mod", "del"), ("mod", "rew_half"), ("del", "rew_half")]


def quart(xs):
    xs = sorted(xs); n = len(xs)
    def at(p):
        k = (n - 1) * p; lo = int(k); hi = min(lo + 1, n - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
    return {"n": n, "median": round(at(.5), 4), "q1": round(at(.25), 4), "q3": round(at(.75), 4), "max": round(xs[-1], 4)}


def v1():
    out = {}
    for name in ("uci_1984_mask", "unga_2020_2025_v5_mask"):
        st = SituationTable.load(PROC / name)
        R, O = st.ratings, st.observed
        out[name] = {"agents": int(R.shape[0]), "issues": int(R.shape[1]),
                     "observed_plus1": int(((R == 1) & O).sum()), "observed_minus1": int(((R == -1) & O).sum()),
                     "observed_zero": int(((R == 0) & O).sum()), "unobserved": int((~O).sum()),
                     "unobserved_share": round(float((~O).mean()), 4)}
    return out


def v2():
    base = json.loads((OUT / "baseline_results.json").read_text())
    out = {}
    for ds, name in (("unga", "unga_2020_2025_v5_mask"), ("uci", "uci_1984_mask")):
        st = SituationTable.load(PROC / name)
        beta, alpha = Fraction(base[ds]["thresholds"]["beta"]), Fraction(base[ds]["thresholds"]["alpha"])
        cr = RB.cr_pairs(st, alpha, "exclude")
        pairs = RB.sample_pairs(cr, n_strata=20, n_random=20, seed=17)
        per = {"ILP": [], "Cost-DP": [], **{f"FPTAS {e}": [] for e in EPS_FPTAS}}
        for a, b, _, _ in pairs:
            pair = st.pair(a, b, missing_policy="exclude")
            ic = RB.issue_cost_vector(pair.issue_ids)
            calls = {"ILP": lambda: solve_pair_ilp(pair, target="AR", beta=beta, alpha=alpha, operators=("mod",), issue_costs=ic),
                     "Cost-DP": lambda: solve_cost_dp(pair, beta=beta, alpha=alpha, operators=("mod",), issue_costs=ic)}
            for e in EPS_FPTAS:
                calls[f"FPTAS {e}"] = (lambda e=e: solve_cost_fptas(pair, beta=beta, alpha=alpha, eps=e, operators=("mod",), issue_costs=ic))
            for key, fn in calls.items():
                ts = []
                for _ in range(10):
                    t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
                per[key].append(1000 * median(ts))
        out[ds] = {k: quart(v) for k, v in per.items()}
        print("V2", ds, json.dumps(out[ds]), flush=True)
    return out


def rand_pair(rng, m):
    a = [rng.choice((-1, 0, 1)) for _ in range(m)]
    b = [-x if rng.random() < 0.7 else rng.choice((-1, 0, 1)) for x in a]
    w = [rng.choice((1, 1, 2, 3)) for _ in range(m)]
    return PairInstance("a", "b", tuple(f"i{i}" for i in range(m)), np.array(a, dtype=np.int8),
                        np.array(b, dtype=np.int8), np.array(w, dtype=np.int64), np.arange(m))


def enum_min(pair, ops, beta, alpha, region):
    menus, _ = build_pair_options(pair, operators=ops, full_mod_menu=True)
    best = None
    for sel in itertools.product(*[range(len(mu)) for mu in menus]):
        ev = evaluate_pair_selection(menus, sel, beta=beta, alpha=alpha)
        if ev["valid"] and ev["region"] == region and (best is None or ev["touched"] < best):
            best = ev["touched"]
    return best


def v3(n_per_cell=60, seed=11):
    rng = random.Random(seed)
    res = {"greedy_AR": [0, 0], "griddp_NR": [0, 0], "robust_AR": [0, 0], "radius_checks": [0, 0]}
    for _ in range(n_per_cell):
        for m in range(2, 6):
            for ops in MENUS:
                b20 = rng.randint(1, 8); a20 = rng.randint(b20 + 2, 19)
                beta, alpha = Fraction(b20, 20), Fraction(a20, 20)
                p = rand_pair(rng, m)
                if p.exact_degree() < alpha:
                    continue
                bf = enum_min(p, ops, beta, alpha, Region.AR)
                g = solve_greedy_flip(p, beta=beta, alpha=alpha, operators=ops)
                ok = (bf is None and g.status.value == "INFEASIBLE") or (bf is not None and g.status.value == "OPTIMAL" and int(g.objective_value) == bf)
                res["greedy_AR"][0] += 1; res["greedy_AR"][1] += int(ok)
                bfn = enum_min(p, ops, beta, alpha, Region.NR)
                d = solve_grid_dp(p, beta=beta, alpha=alpha, operators=ops)
                ok = (bfn is None and d.status.value == "INFEASIBLE") or (bfn is not None and d.status.value == "OPTIMAL" and int(d.objective_value) == bfn)
                res["griddp_NR"][0] += 1; res["griddp_NR"][1] += int(ok)
                for eps in (Fraction(1, 20), Fraction(1, 10), Fraction(1, 5)):
                    r = solve_greedy_flip(p, beta=beta, alpha=alpha, operators=ops, epsilon=eps, transition_robust=True)
                    D0 = p.exact_degree()
                    if D0 < min(Fraction(1), alpha + eps):
                        ok = r.status.value == "INVALID_SOURCE"
                    else:
                        bfr = enum_min(p, ops, max(Fraction(0), beta - eps), alpha, Region.AR)
                        ok = (bfr is None and r.status.value == "INFEASIBLE") or (bfr is not None and r.status.value == "OPTIMAL" and int(r.objective_value) == bfr)
                    res["robust_AR"][0] += 1; res["robust_AR"][1] += int(ok)
                if g.status.value == "OPTIMAL":
                    D0, Dp = p.exact_degree(), g.post_degree
                    rho_src = Fraction(1) if D0 == 1 else D0 - alpha
                    rho_post = Fraction(1) if Dp == 0 else beta - Dp
                    rho = min(rho_src, rho_post)
                    def robust(e):
                        return Dp <= max(Fraction(0), beta - e) and D0 >= min(Fraction(1), alpha + e)
                    ok = robust(rho) and (rho >= 1 or not robust(rho + Fraction(1, 10**6)))
                    res["radius_checks"][0] += 1; res["radius_checks"][1] += int(ok)
    return {k: {"instances": v[0], "agree": v[1]} for k, v in res.items()}


def v4():
    x = json.loads((OUT / "revision_extras.json").read_text())
    out = {}
    for ds in ("unga", "uci"):
        rows = x[ds]["E1"]["rows"]
        km = [r for r in rows if r.get("k_star") == r["m"]]
        kp = [r for r in rows if r.get("k_star") == r.get("n_positive_gain")]
        out[ds] = {"k_star_equals_m": len(km), "k_star_equals_positive_gain_count": len(kp),
                   "unique_support": sum(1 for r in rows if r.get("unique_support")),
                   "unique_and_k_star_equals_positive_gain_count": sum(1 for r in kp if r.get("unique_support")),
                   "examples": [(r["a"], r["b"], r["m"], r["k_star"]) for r in kp][:6]}
    return out


def main():
    t0 = time.time()
    rep = {"V1_dataset_counts": v1(), "V4_kstar": v4()}
    print(json.dumps(rep, indent=1), flush=True)
    rep["V3_regressions"] = v3()
    print("V3", json.dumps(rep["V3_regressions"]), flush=True)
    rep["V2_cost_timing_ms"] = v2()
    rep["wall_seconds"] = round(time.time() - t0, 1)
    (OUT / "revision_checks.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("WROTE", rep["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
