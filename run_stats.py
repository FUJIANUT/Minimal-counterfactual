"""Repeated-run statistics for timing and stochastic experiments.

R1  issue-count sweep (same generator as run_scaling S1), repeated timings
R2  weight-granularity sweep (same generator as run_scaling S2), repeated timings
R3  action-menu contrast on BOTH generators (equal weights and weights 1..8)
R4  Safe-ILP agent sweep (same generator as run_scaling S4), repeated, with the
    number of constraints that involve a target agent (the only bystanders a
    modification-only plan can move)
R5  genetic baseline over many seeds on all-opposed equal-weight instances
    (as in run_extended E1) and on heterogeneous-gain instances

Every timing record keeps all repetitions plus median, interquartile range,
mean, standard deviation, and a normal-approximation 95% confidence interval
of the mean. Output: results/stats_results.json. Usage: run_stats.py [R1 R2 R3 R4 R5];
a partial run keeps the other parts of an existing results file.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from fractions import Fraction
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from mcie import baselines as B
from mcie.model import PairInstance
from mcie.solvers import solve_greedy_flip, solve_grid_dp, solve_pair_ilp, solve_safe_ilp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_scaling import scaled_H, synth_pair, synth_table  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
BETA, ALPHA = Fraction(1, 4), Fraction(3, 4)


def summarize(xs):
    xs = list(xs)
    q = np.percentile(xs, [25, 50, 75])
    sd = stdev(xs) if len(xs) > 1 else 0.0
    half = 1.96 * sd / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return {"n": len(xs), "values": [round(x, 6) for x in xs], "median": round(float(q[1]), 6),
            "q1": round(float(q[0]), 6), "q3": round(float(q[2]), 6), "mean": round(mean(xs), 6),
            "sd": round(sd, 6), "ci95": [round(mean(xs) - half, 6), round(mean(xs) + half, 6)]}


def reps_ms(fn, repeats):
    ts = []
    out = None
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t) * 1000.0)
    return summarize(ts), out


def slope_with_ci(xs, ys):
    """log-log least-squares slope with a 95% CI from the slope standard error."""
    lx = np.log(np.asarray(xs, float))
    ly = np.log(np.asarray(ys, float))
    n = len(lx)
    if n < 3:
        return None
    b, a = np.polyfit(lx, ly, 1)
    resid = ly - (a + b * lx)
    se = math.sqrt((resid @ resid) / (n - 2) / ((lx - lx.mean()) @ (lx - lx.mean())))
    tcrit = {3: 12.706, 4: 4.303, 5: 3.182, 6: 2.776, 7: 2.571, 8: 2.447}.get(n, 2.0)
    return {"slope": round(float(b), 3), "ci95": [round(float(b - tcrit * se), 3), round(float(b + tcrit * se), 3)],
            "n_points": n}


def r1():
    rows = []
    for m in [64, 128, 256, 512, 1024, 2048, 4096]:
        p = synth_pair(m)
        g, _ = reps_ms(lambda: solve_greedy_flip(p, beta=BETA, alpha=ALPHA, operators=("mod",)), 10)
        i, _ = reps_ms(lambda: solve_pair_ilp(p, target="AR", beta=BETA, alpha=ALPHA, operators=("mod",)), 10)
        rec = {"m": m, "greedy_ms": g, "ilp_ar_ms": i}
        if m <= 2048:
            d, _ = reps_ms(lambda: solve_grid_dp(p, beta=BETA, alpha=ALPHA, operators=("mod",),
                                                 max_states=20_000_000), 10 if m <= 1024 else 5)
            rec["griddp_ms"] = d
        rows.append(rec)
        print("R1", m, {k: v["median"] for k, v in rec.items() if isinstance(v, dict)}, flush=True)
    return rows


def r2():
    rows = []
    for wK in [1, 4, 16, 64, 256]:
        p = synth_pair(256, w_range=wK, seed=1)
        g, _ = reps_ms(lambda: solve_greedy_flip(p, beta=BETA, alpha=ALPHA, operators=("mod",)), 10)
        d, res = reps_ms(lambda: solve_grid_dp(p, beta=BETA, alpha=ALPHA, operators=("mod",),
                                               max_states=60_000_000, max_scaled_weight=400_000),
                         10 if wK <= 64 else 5)
        rows.append({"w_range": wK, "H": scaled_H(p), "greedy_ms": g, "griddp_ms": d,
                     "griddp_status": res.status.value})
        print("R2", wK, g["median"], d["median"], flush=True)
    return rows


def r3():
    rows = []
    for gen, kw in [("equal_weights", {"w_range": 1}), ("weights_1_to_8", {"w_range": 8, "seed": 2})]:
        p = synth_pair(256, **kw)
        for ops in [("mod",), ("mod", "del")]:
            d, res = reps_ms(lambda: solve_grid_dp(p, beta=BETA, alpha=ALPHA, operators=ops,
                                                   max_states=60_000_000, max_scaled_weight=400_000), 5)
            rows.append({"generator": gen, "m": 256, "H": scaled_H(p), "operators": "+".join(ops),
                         "griddp_ms": d, "status": res.status.value,
                         "objective": str(res.objective_value)})
            print("R3", gen, ops, d["median"], res.status.value, flush=True)
    return rows


def r4():
    rows = []
    for n in [20, 40, 80, 120, 160, 200]:
        st = synth_table(n, 40, seed=n)
        res = None
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            res = solve_safe_ilp(st, agent_a="g0", agent_b="g1", beta=BETA, alpha=ALPHA, target="NR",
                                 operators=("mod",), missing_policy="error", time_limit=120)
            ts.append(time.perf_counter() - t)
        rows.append({"n": n, "bystanders": n * (n - 1) // 2 - 1, "incident_bystanders": 2 * (n - 2),
                     "n_constraints": res.details.get("n_constraints"),
                     "n_variables": res.details.get("n_variables"), "status": res.status.value,
                     "wall_s": summarize(ts)})
        print("R4", n, res.status.value, round(median(ts), 3), flush=True)
    return rows


def hetero_pair(m, seed):
    """Random ternary pair with weights 1..8 whose degree is in CR at (1/4, 3/4)."""
    rng = random.Random(seed)
    while True:
        a = np.array([rng.choice((-1, 0, 1)) for _ in range(m)], dtype=np.int8)
        b = np.array([-x if rng.random() < 0.85 else rng.choice((-1, 0, 1)) for x in a], dtype=np.int8)
        w = np.array([rng.randint(1, 8) for _ in range(m)], dtype=np.int64)
        p = PairInstance("a", "b", tuple(f"i{i}" for i in range(m)), a, b, w, np.arange(m))
        if p.exact_degree() >= ALPHA:
            return p
        seed += 1000
        rng = random.Random(seed)


def r5(n_seeds=20):
    out = {}
    for family in ("all_opposed_equal_weight", "heterogeneous_gain"):
        rows = []
        for m in [8, 16, 32, 64, 128, 256]:
            p = synth_pair(m) if family == "all_opposed_equal_weight" else hetero_pair(m, seed=m)
            opt = int(solve_greedy_flip(p, beta=BETA, alpha=ALPHA, operators=("mod",)).objective_value)
            ratios, reached, times = [], 0, []
            for s in range(n_seeds):
                t = time.perf_counter()
                ga = B.liu_genetic(p, beta=BETA, alpha=ALPHA, target="AR", seed=s, pop_size=80, generations=200)
                times.append(time.perf_counter() - t)
                if ga.reached:
                    reached += 1
                    ratios.append(ga.cardinality / opt)
            rows.append({"m": m, "exact": opt, "seeds": n_seeds, "reached": reached,
                         "matched_exact": sum(1 for r in ratios if abs(r - 1.0) < 1e-12),
                         "ratio": summarize(ratios) if ratios else None, "runtime_s": summarize(times)})
            print("R5", family, m, opt, reached, rows[-1]["ratio"] and rows[-1]["ratio"]["mean"], flush=True)
        out[family] = rows
    return out


PARTS = {
    "R1": ("R1_issue_count", r1),
    "R2": ("R2_weight_granularity", r2),
    "R3": ("R3_menu_contrast", r3),
    "R4": ("R4_safe_agents", r4),
    "R5": ("R5_genetic", r5),
}


def main():
    """Run all parts, or only the parts named on the command line (e.g. ``R1 R2``).

    A partial run keeps the other parts of an existing results/stats_results.json.
    Slopes for the ILP (NR) and UnitModNR rows are added by ``run_supplements.py timing_stats``.
    """
    wanted = [p.upper() for p in sys.argv[1:]] or list(PARTS)
    unknown = sorted(set(wanted) - set(PARTS))
    if unknown:
        raise SystemExit(f"unknown parts: {unknown}; choose from {sorted(PARTS)}")
    t0 = time.time()
    path = OUT / "stats_results.json"
    if set(wanted) != set(PARTS) and path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
    else:
        report = {}
    report["note"] = "repeated-run statistics; thresholds (beta, alpha) = (1/4, 3/4)"
    for part in wanted:
        key, fn = PARTS[part]
        report[key] = fn()
    r1rows, r2rows = report["R1_issue_count"], report["R2_weight_granularity"]
    report["loglog_slopes"] = {
        "greedy_in_m": slope_with_ci([r["m"] for r in r1rows], [r["greedy_ms"]["median"] for r in r1rows]),
        "griddp_in_m": slope_with_ci([r["m"] for r in r1rows if "griddp_ms" in r],
                                     [r["griddp_ms"]["median"] for r in r1rows if "griddp_ms" in r]),
        "ilp_ar_in_m": slope_with_ci([r["m"] for r in r1rows], [r["ilp_ar_ms"]["median"] for r in r1rows]),
        "griddp_in_H": slope_with_ci([r["H"] for r in r2rows], [r["griddp_ms"]["median"] for r in r2rows]),
        "greedy_in_H": slope_with_ci([r["H"] for r in r2rows], [r["greedy_ms"]["median"] for r in r2rows]),
        "safe_constraints_in_n": slope_with_ci([r["n"] for r in report["R4_safe_agents"]],
                                               [r["n_constraints"] for r in report["R4_safe_agents"]]),
        "safe_time_in_n": slope_with_ci([r["n"] for r in report["R4_safe_agents"]],
                                        [r["wall_s"]["median"] for r in report["R4_safe_agents"]]),
    }
    report["parts_last_run"] = wanted
    report["wall_seconds_last_run"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SLOPES", json.dumps(report["loglog_slopes"]), flush=True)
    print("WROTE", OUT / "stats_results.json", flush=True)


if __name__ == "__main__":
    main()
