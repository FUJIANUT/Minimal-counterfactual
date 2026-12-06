"""Heterogeneous-cost alliance study for Theorem 12 on the sampled real-data pairs.

Uses exactly the pairs, costs, menus, and thresholds of run_baselines.py
(seed-17 stratified-plus-random conflict pairs; issue costs 1 + (7 i mod 5);
modification menu; quantile thresholds) and compares, per pair:
  ILP optimum, Cost-DP optimum (exact DP of Theorem 12), and Cost-FPTAS for
  several eps, reporting agreement, observed approximation error, and runtime.
Output: results/costdp_results.json
"""

from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path
from statistics import median

from mcie.model import SituationTable
from mcie.solvers import solve_cost_dp, solve_cost_fptas, solve_pair_ilp

import run_baselines as RB

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
EPS = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 10), Fraction(1, 20)]


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t


def run(name, policy, beta, alpha):
    st = SituationTable.load(RB.PROC / name)
    cr = RB.cr_pairs(st, alpha, policy)
    sampled = RB.sample_pairs(cr, n_strata=20, n_random=20, seed=17)
    rows = []
    for a, b, kind, d0 in sampled:
        pair = st.pair(a, b, missing_policy=policy)
        ic = RB.issue_cost_vector(pair.issue_ids)
        ilp, t_ilp = timed(lambda: solve_pair_ilp(pair, target="AR", beta=beta, alpha=alpha,
                                                   operators=("mod",), issue_costs=ic))
        dp, t_dp = timed(lambda: solve_cost_dp(pair, beta=beta, alpha=alpha, operators=("mod",),
                                               issue_costs=ic))
        rec = {"a": a, "b": b, "sample": kind, "m": len(pair.issue_ids),
               "ilp_cost": str(ilp.objective_value), "ilp_s": round(t_ilp, 4),
               "costdp_cost": str(dp.objective_value), "costdp_s": round(t_dp, 4),
               "costdp_status": dp.status.value, "costdp_states": dp.details.get("states"),
               "agree": ilp.objective_value == dp.objective_value, "fptas": {}}
        for eps in EPS:
            fp, t_fp = timed(lambda: solve_cost_fptas(pair, beta=beta, alpha=alpha, eps=eps,
                                                      operators=("mod",), issue_costs=ic))
            ratio = (fp.objective_value / dp.objective_value) if (fp.objective_value and dp.objective_value) else None
            rec["fptas"][str(eps)] = {"cost": str(fp.objective_value), "status": fp.status.value,
                                      "ratio": float(ratio) if ratio is not None else None,
                                      "within_bound": bool(ratio is not None and ratio <= 1 + eps),
                                      "s": round(t_fp, 4), "Cmax": fp.details.get("Cmax"),
                                      "LB_source": fp.details.get("LB_source")}
        rows.append(rec)
        print(name, a, b, rec["m"], "agree" if rec["agree"] else "DISAGREE", rec["ilp_s"], rec["costdp_s"],
              {e: rec["fptas"][e]["ratio"] for e in rec["fptas"]}, flush=True)
    return rows


def summary(rows):
    out = {"n_pairs": len(rows), "ilp_costdp_agree": sum(r["agree"] for r in rows),
           "median_ilp_s": round(median(r["ilp_s"] for r in rows), 4),
           "median_costdp_s": round(median(r["costdp_s"] for r in rows), 4), "fptas": {}}
    for eps in EPS:
        e = str(eps)
        ratios = [r["fptas"][e]["ratio"] for r in rows if r["fptas"][e]["ratio"] is not None]
        out["fptas"][e] = {"within_bound": sum(r["fptas"][e]["within_bound"] for r in rows),
                           "exact_hits": sum(1 for x in ratios if abs(x - 1) < 1e-12),
                           "max_ratio": round(max(ratios), 4) if ratios else None,
                           "mean_ratio": round(sum(ratios) / len(ratios), 5) if ratios else None,
                           "median_s": round(median(r["fptas"][e]["s"] for r in rows), 4)}
    return out


def main():
    base = json.loads((OUT / "baseline_results.json").read_text(encoding="utf-8"))
    report = {}
    for ds, name, policy in [("unga", "unga_2020_2025_v5_mask", "exclude"), ("uci", "uci_1984_mask", "exclude")]:
        beta, alpha = Fraction(base[ds]["thresholds"]["beta"]), Fraction(base[ds]["thresholds"]["alpha"])
        rows = run(name, policy, beta, alpha)
        report[ds] = {"thresholds": {"beta": str(beta), "alpha": str(alpha)}, "summary": summary(rows), "rows": rows}
        print(ds, json.dumps(report[ds]["summary"]), flush=True)
    (OUT / "costdp_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", OUT / "costdp_results.json", flush=True)


if __name__ == "__main__":
    main()
