"""Explanation structure of unit-cost alliance optima on sampled real-data conflict pairs.

For every sampled pair (modification menu, quantile thresholds, mask policy) this script
records, from exact rational arithmetic:
  size        k* (GreedyFlip optimum), agenda size m, k*/m, D0, post-degree D_pi;
  uniqueness  exact test: the minimum support is unique iff k* equals the number of
              positive-gain issues or S_k* - g_(k*) + g_(k*+1) < Theta;
  count       exact number of minimum-cardinality supports (k*-subsets whose maximal
              gains reach Theta), by dynamic programming over gain classes;
  core        issues contained in every minimum support: t in the top-k* set with
              S_k* - g_t + g_(k*+1) < Theta;
  radius      full-box transition-robustness radius of the returned optimum
              (Proposition 18); GreedyFlip attains the largest radius among
              minimum-cardinality plans because it maximizes the total gain;
  price       Robust-GreedyFlip cardinality at eps in {0, 1/100, 1/50, 1/20, 1/10}.
Gains are g_t = w_t d_t (full alignment) and Theta = sum_t w_t (d_t - beta), so the
alliance test after modifying a set S is sum_{t in S} g_t >= Theta.

Samples: "e2" reproduces the side-effect sample of run_extended.py (seed 23, 75 strata
plus 75 random conflict pairs); "baseline" reproduces run_baselines.py (seed 17,
20 strata plus 20 random).
Output: results/structure_results.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

from mcie import thresholds as T
from mcie.model import SituationTable, integerize_weights
from mcie.solvers import solve_greedy_flip

import run_baselines as RB
import run_extended as RE

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
EPS = [Fraction(0), Fraction(1, 100), Fraction(1, 50), Fraction(1, 20), Fraction(1, 10)]
DATASETS = [("unga", "unga_2020_2025_v5_mask", "exclude"), ("uci", "uci_1984_mask", "exclude")]


def count_min_supports(gains, k, theta, cap_states=2_000_000):
    """Number of k-subsets of the positive gains whose sum reaches theta."""
    classes = sorted(Counter(gains).items(), reverse=True)
    states = {(0, Fraction(0)): 1}
    for value, n in classes:
        new = {}
        for (c, s), ways in states.items():
            for j in range(0, min(n, k - c) + 1):
                key = (c + j, s + j * value)
                new[key] = new.get(key, 0) + ways * math.comb(n, j)
        states = new
        if len(states) > cap_states:
            return None
    return sum(w for (c, s), w in states.items() if c == k and s >= theta)


def structure(pair, beta, alpha):
    bw = integerize_weights(pair.weights)
    d2 = pair.doubled_distances
    m = len(pair.issue_ids)
    gains_all = [Fraction(int(bw[t]) * int(d2[t]), 2) for t in range(m)]
    W = sum(int(x) for x in bw)
    theta = sum(gains_all) - beta * W
    D0 = pair.exact_degree()
    gf = solve_greedy_flip(pair, beta=beta, alpha=alpha, operators=("mod",))
    rec = {"m": m, "D0": float(D0), "gf_status": gf.status.value}
    if gf.status.value != "OPTIMAL":
        return rec
    k = int(gf.objective_value)
    pos = sorted((g for g in gains_all if g > 0), reverse=True)
    S_k = sum(pos[:k])
    g_next = pos[k] if k < len(pos) else Fraction(0)
    unique = not (k < len(pos) and S_k - pos[k - 1] + g_next >= theta)
    count = count_min_supports(pos, k, theta)
    core = sum(1 for g in pos[:k] if S_k - g + g_next < theta)
    Dpi = gf.post_degree
    rho_src = Fraction(1) if D0 == 1 else D0 - alpha
    rho_post = Fraction(1) if Dpi == 0 else beta - Dpi
    rec.update({
        "k_star": k, "frac_touched": k / m, "n_positive_gain": len(pos),
        "D_post": float(Dpi), "degree_drop": float(D0 - Dpi), "required_drop": float(D0 - beta),
        "unique_support": unique, "n_min_supports": str(count) if count is not None else None,
        "log10_n_min_supports": (math.log10(count) if count else None),
        "necessary_core": core, "core_frac_of_k": core / k if k else None,
        "radius_post": float(rho_post), "radius_src": float(rho_src),
        "radius_transition": float(min(rho_post, rho_src)), "on_boundary": Dpi == beta,
        "gain_classes": {str(v): n for v, n in sorted(Counter(pos).items(), reverse=True)},
    })
    price = {}
    for eps in EPS:
        r = solve_greedy_flip(pair, beta=beta, alpha=alpha, operators=("mod",), epsilon=eps, transition_robust=True)
        price[str(eps)] = int(r.objective_value) if r.status.value == "OPTIMAL" else r.status.value
    rec["robust_k"] = price
    return rec


def summarize(rows):
    ok = [r for r in rows if "k_star" in r]
    n = len(ok)
    def q(xs):
        xs = sorted(xs)
        return {"min": round(xs[0], 4), "q1": round(xs[len(xs) // 4], 4), "median": round(median(xs), 4),
                "q3": round(xs[(3 * len(xs)) // 4], 4), "max": round(xs[-1], 4), "mean": round(sum(xs) / len(xs), 4)}
    nonunique = sum(1 for r in ok if not r["unique_support"])
    out = {"n_pairs": n, "frac_touched": q([r["frac_touched"] for r in ok]), "k_star": q([r["k_star"] for r in ok]),
           "m": q([r["m"] for r in ok]), "nonunique_exact": nonunique, "nonunique_rate": round(nonunique / n, 4),
           "wilson95_nonunique": wilson(nonunique, n),
           "log10_n_min_supports": q([r["log10_n_min_supports"] for r in ok if r["log10_n_min_supports"] is not None]),
           "core_frac_of_k": q([r["core_frac_of_k"] for r in ok]),
           "pairs_with_empty_core": sum(1 for r in ok if r["necessary_core"] == 0),
           "radius_transition": q([r["radius_transition"] for r in ok]),
           "on_boundary": sum(1 for r in ok if r["on_boundary"]),
           "radius_post_zero_or_below_0.01": sum(1 for r in ok if r["radius_post"] < 0.01)}
    price = {}
    for eps in EPS[1:]:
        e = str(eps)
        incs, infeasible = [], 0
        for r in ok:
            v = r["robust_k"][e]
            if isinstance(v, int):
                incs.append((v - r["k_star"]) / r["k_star"])
            else:
                infeasible += 1
        price[e] = {"n_feasible": len(incs), "n_not_robust_source_or_infeasible": infeasible,
                    "rel_increase": q(incs) if incs else None}
    out["robust_price"] = price
    return out


def wilson(x, n, z=1.959964):
    if n == 0:
        return None
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


def main():
    samples = sys.argv[1:] or ["e2", "baseline"]
    report = {"note": "unit-cost alliance (modification menu), quantile thresholds (1/3, 9/10), mask policy"}
    t0 = time.time()
    for key, name, policy in DATASETS:
        st = SituationTable.load(RE.PROC / name)
        degs = T.exact_pairwise_degrees(st, missing_policy=policy, skip_empty_pairs=True)
        qt = T.quantile_thresholds(degs, lower_quantile="1/3", upper_quantile="9/10")
        beta, alpha = qt.beta, qt.alpha
        report[key] = {"thresholds": {"beta": str(beta), "alpha": str(alpha)}}
        for sample in samples:
            if sample == "e2":
                pairs = RE.sample_cr(st, alpha, policy, n_strata=75, n_random=75, seed=23)
            else:
                cr = RB.cr_pairs(st, alpha, policy)
                pairs = [(a, b) for a, b, _, _ in RB.sample_pairs(cr, n_strata=20, n_random=20, seed=17)]
            rows = []
            for a, b in pairs:
                rec = structure(st.pair(a, b, missing_policy=policy), beta, alpha)
                rec.update({"a": a, "b": b})
                rows.append(rec)
            report[key][sample] = {"summary": summarize(rows), "rows": rows}
            print(key, sample, json.dumps(report[key][sample]["summary"]), flush=True)
    report["wall_seconds"] = round(time.time() - t0, 1)
    (OUT / "structure_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", OUT / "structure_results.json", flush=True)


if __name__ == "__main__":
    main()
