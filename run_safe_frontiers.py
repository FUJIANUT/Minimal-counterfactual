"""Cost-versus-budget frontiers for UNGA pairs with a nontrivial trade-off (plan E5, Figure 6b).

For each listed (pair, target) of the matched Safe study, solve min cost subject to at most h
bystander region changes for every integer h between h_min and h_dagger (h = 0 included when the
hard-Safe program is feasible). Same complete table, thresholds, menu, and model as
run_safe_matched.py. Output: results/safe_frontiers_unga.json
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from mcie import thresholds as T
from mcie.model import Region, SituationTable
from mcie.solvers.safe_budget import SafeBudgetModel

ROOT = Path(__file__).resolve().parent
PROC, OUT = ROOT / "data" / "processed", ROOT / "results"
TL = 300


def main():
    st = SituationTable.load(PROC / "unga_2020_2025_v5_neutral")
    degs = T.exact_pairwise_degrees(st, missing_policy="error", skip_empty_pairs=False)
    q = T.quantile_thresholds(degs, lower_quantile="1/3", upper_quantile="9/10")
    matched = {(r["a"], r["b"], r["target"]): r for r in json.loads((OUT / "safe_matched_unga.json").read_text())["unga"]["rows"]}
    todo = []
    for (a, b, tgt), r in matched.items():
        hd, hm = r["h_dagger"], r["h_min"]
        if hd.get("status") != "OPTIMAL" or hm.get("status") != "OPTIMAL":
            continue
        lo, hi = hm["objective"], hd["objective"]
        if os.environ.get("FRONTIER_TARGETS") and tgt not in os.environ["FRONTIER_TARGETS"].split(","):
            continue
        if hi > lo:
            todo.append((a, b, tgt, r["c_loc"], list(range(lo, hi + 1))))
    out = {"thresholds": {"beta": str(q.beta), "alpha": str(q.alpha)}, "time_limit_s": TL, "frontiers": []}
    t0 = time.time()
    for a, b, tgt, c_loc, hs in todo:
        m = SafeBudgetModel(st, a, b, q.beta, q.alpha, Region(tgt))
        pts = []
        for h in hs:
            r = m.solve("cost", h=h, time_limit=TL)
            pts.append({"h": h, "status": r["status"], "cost": r.get("cost"), "lower_bound": r.get("lower_bound"),
                        "bystander_changes": r.get("bystander_changes"), "seconds": round(r["seconds"], 1)})
            print(a, b, tgt, h, r["status"], r.get("cost"), r.get("bystander_changes"), round(r["seconds"], 1), flush=True)
        out["frontiers"].append({"a": a, "b": b, "target": tgt, "c_loc": c_loc, "points": pts})
    out["wall_seconds"] = round(time.time() - t0, 1)
    suffix = os.environ.get("FRONTIER_SUFFIX", "")
    (OUT / f"safe_frontiers_unga{suffix}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("WROTE", out["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
