"""Repeated real-data timings for the Table 7 workload.

Workload (as configs/main_unga.yaml): the 20 top-conflict pairs by exact degree (ties by
agent identifiers), mask policy; GreedyFlip and ILP for the alliance target with the
menu {mod, del}; GridDP and ILP for the neutrality target with the menu {mod}.
Each solver call is repeated 10 times. Two threshold regimes: the quantile protocol
(1/3, 9/10) and the illustrative pair (1/4, 3/4).
Per pair we keep the median over repetitions; the summary reports, across pairs, the
median, interquartile range, and maximum of the per-pair medians, the median relative
IQR within pairs, and the intervention sizes. Objectives are checked for agreement
between the specialized solver and the ILP.
Output: results/timing_results.json
"""

from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path
from statistics import median

from mcie import thresholds as T
from mcie.model import SituationTable
from mcie.solvers import solve_greedy_flip, solve_grid_dp, solve_pair_ilp

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results"
REPS = 10
NPAIRS = 20


def quart(xs):
    xs = sorted(xs)
    n = len(xs)
    def at(p):
        k = (n - 1) * p
        lo, hi = int(k), min(int(k) + 1, n - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
    return at(0.25), at(0.5), at(0.75)


def top_pairs(st, alpha, policy):
    """Top-conflict pairs by exact degree (ties by identifiers); pairs without a common issue are skipped."""
    ids = list(st.agent_ids)
    cand = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            try:
                d = st.pair(a, b, missing_policy=policy).exact_degree()
            except ValueError:
                continue
            if d >= alpha:
                cand.append((-d, a, b))
    cand.sort()
    return [(a, b) for _, a, b in cand[:NPAIRS]]


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t


def run(st, policy, beta, alpha):
    jobs = {
        ("GreedyFlip", "AR"): lambda p: solve_greedy_flip(p, beta=beta, alpha=alpha, operators=("mod", "del")),
        ("ILP", "AR"): lambda p: solve_pair_ilp(p, target="AR", beta=beta, alpha=alpha, operators=("mod", "del"), time_limit=300),
        ("GridDP", "NR"): lambda p: solve_grid_dp(p, beta=beta, alpha=alpha, operators=("mod",), max_states=2_000_000, time_limit=300),
        ("ILP", "NR"): lambda p: solve_pair_ilp(p, target="NR", beta=beta, alpha=alpha, operators=("mod",), time_limit=300),
    }
    rows = []
    for a, b in top_pairs(st, alpha, policy):
        pair = st.pair(a, b, missing_policy=policy)
        rec = {"a": a, "b": b, "m": len(pair.issue_ids), "D0": str(pair.exact_degree()), "solvers": {}}
        for (solver, target), fn in jobs.items():
            times, objs, statuses = [], set(), set()
            for _ in range(REPS):
                res, t = timed(lambda: fn(pair))
                times.append(t)
                statuses.add(res.status.value)
                objs.add(str(res.objective_value))
            q1, med, q3 = quart(times)
            rec["solvers"][f"{solver}_{target}"] = {"status": sorted(statuses), "objective": sorted(objs),
                                                   "median_s": med, "q1_s": q1, "q3_s": q3,
                                                   "min_s": min(times), "max_s": max(times)}
        ga, ia = rec["solvers"]["GreedyFlip_AR"]["objective"], rec["solvers"]["ILP_AR"]["objective"]
        gn, inr = rec["solvers"]["GridDP_NR"]["objective"], rec["solvers"]["ILP_NR"]["objective"]
        rec["agree_AR"], rec["agree_NR"] = ga == ia, gn == inr
        rows.append(rec)
        print(a, b, rec["m"], {k: round(v["median_s"], 5) for k, v in rec["solvers"].items()},
              ga, gn, rec["agree_AR"], rec["agree_NR"], flush=True)
    return rows


def summary(rows):
    out = {"n_pairs": len(rows), "reps": REPS, "agree_AR": sum(r["agree_AR"] for r in rows),
           "agree_NR": sum(r["agree_NR"] for r in rows),
           "m_range": [min(r["m"] for r in rows), max(r["m"] for r in rows)]}
    for key in ("GreedyFlip_AR", "ILP_AR", "GridDP_NR", "ILP_NR"):
        meds = [r["solvers"][key]["median_s"] for r in rows]
        riqr = [(r["solvers"][key]["q3_s"] - r["solvers"][key]["q1_s"]) / r["solvers"][key]["median_s"] for r in rows]
        q1, med, q3 = quart(meds)
        out[key] = {"median_of_pair_medians_s": round(med, 6), "q1_s": round(q1, 6), "q3_s": round(q3, 6),
                    "max_pair_median_s": round(max(meds), 6), "median_within_pair_rel_iqr": round(median(riqr), 4)}
    for key, tgt in (("GreedyFlip_AR", "AR"), ("GridDP_NR", "NR")):
        ks = [int(Fraction(r["solvers"][key]["objective"][0])) for r in rows if r["solvers"][key]["objective"][0] != "None"]
        if ks:
            q1, med, q3 = quart(ks)
            out[f"touched_{tgt}"] = {"median": med, "min": min(ks), "max": max(ks)}
            out[f"touched_frac_{tgt}"] = {"median": round(median(k / r["m"] for k, r in zip(ks, rows)), 4)}
    return out


def main():
    report = {"note": __doc__.strip().splitlines()[0]}
    t0 = time.time()
    for ds, name, policy in [("unga", "unga_2020_2025_v5_mask", "exclude"), ("uci", "uci_1984_mask", "exclude")]:
        st = SituationTable.load(PROC / name)
        degs = T.exact_pairwise_degrees(st, missing_policy=policy, skip_empty_pairs=True)
        q = T.quantile_thresholds(degs, lower_quantile="1/3", upper_quantile="9/10")
        report[ds] = {}
        for regime, (beta, alpha) in (("quantile", (q.beta, q.alpha)), ("illustrative", (Fraction(1, 4), Fraction(3, 4)))):
            print("==", ds, regime, beta, alpha, flush=True)
            rows = run(st, policy, beta, alpha)
            report[ds][regime] = {"thresholds": {"beta": str(beta), "alpha": str(alpha)}, "summary": summary(rows), "rows": rows}
            print(ds, regime, json.dumps(report[ds][regime]["summary"]), flush=True)
    report["wall_seconds"] = round(time.time() - t0, 1)
    (OUT / "timing_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", OUT / "timing_results.json", flush=True)


if __name__ == "__main__":
    main()
