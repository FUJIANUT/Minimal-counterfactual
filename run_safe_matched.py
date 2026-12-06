"""Matched Safe study (plan E5): local optima versus hard and budgeted MCIE-Safe.

Complete (neutral-policy) tables; quantile thresholds (1/3, 9/10) computed on those tables;
modification-only menu; unit costs; both targets. Pairs per dataset: the five highest-degree
conflict pairs with no agent repeated, five seeded random conflict pairs (seed 31), and, for
UNGA, the running pair Nicaragua-United States.
Per pair and target:
  c_loc       local optimum (GreedyFlip for AR, GridDP for NR);
  default     bystander region changes of the returned local plan (its own side choice);
  h_dagger    fewest bystander changes among plans of cost at most c_loc;
  hard        hard-Safe optimum (h = 0) or INFEASIBLE, timed over 3 runs;
  h_min       fewest bystander changes over all plans reaching the target, and the
              minimum cost among plans with at most h_min changes;
  model size  variables, rows built (incident pairs only), rows of the full model.
For the running pair the frontier gives the minimum cost at six values of h between
h_min and h_dagger. Every plan is re-evaluated exactly (SafeBudgetModel.evaluate).
Each solve has a 300 s HiGHS time limit; when it is reached, the incumbent and the proven lower
bound are both recorded. Output: results/safe_matched_uci.json and results/safe_matched_unga.json
"""

from __future__ import annotations

import json
import random
import time
from fractions import Fraction
from pathlib import Path
from statistics import median

from mcie import thresholds as T
from mcie.model import Region, SituationTable
from mcie.solvers import solve_greedy_flip, solve_grid_dp
from mcie.solvers.safe_budget import SafeBudgetModel

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results"
import os
TL = int(os.environ.get("SAFE_TL", "300"))


def select_pairs(st, alpha, running=None, seed=31):
    ids = list(st.agent_ids)
    cr = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            d = st.pair(a, b, missing_policy="error").exact_degree()
            if d >= alpha:
                cr.append((-d, a, b))
    cr.sort()
    top, used = [], set()
    for _, a, b in cr:
        if a in used or b in used:
            continue
        top.append((a, b)); used |= {a, b}
        if len(top) == 5:
            break
    rng = random.Random(seed)
    rest = [(a, b) for _, a, b in cr if (a, b) not in top]
    rand = rng.sample(rest, 5)
    out = [("top", a, b) for a, b in top] + [("random", a, b) for a, b in rand]
    if running:
        out.append(("running", *running))
    return out, len(cr)


def local_plan(st, a, b, beta, alpha, target):
    pair = st.pair(a, b, missing_policy="error")
    if target == Region.AR:
        res = solve_greedy_flip(pair, beta=beta, alpha=alpha, operators=("mod",))
    else:
        res = solve_grid_dp(pair, beta=beta, alpha=alpha, operators=("mod",), max_states=2_000_000)
    if res.status.value != "OPTIMAL":
        return res.status.value, None, None
    ia, ib = st.agent_index(a), st.agent_index(b)
    acts = []
    for act in res.plan:
        side = act.metadata.get("changed_side")
        acts.append((int(pair.source_issue_indices[act.issue_index]), ia if side == "a" else ib, int(act.metadata["new_rating"])))
    return "OPTIMAL", int(res.objective_value), acts


def study(st, beta, alpha, pairs):
    rows = []
    for kind, a, b in pairs:
        for target in (Region.AR, Region.NR):
            rec = {"kind": kind, "a": a, "b": b, "target": target.value}
            status, c_loc, acts = local_plan(st, a, b, beta, alpha, target)
            rec["local_status"], rec["c_loc"] = status, c_loc
            t0 = time.perf_counter()
            model = SafeBudgetModel(st, a, b, beta, alpha, target)
            rec["build_s"] = round(time.perf_counter() - t0, 3)
            rec["D0"] = str(model.D0)
            rec["size"] = model.size
            if c_loc is None:
                rows.append(rec); continue
            rec["default"] = model.evaluate(acts)
            hard_runs = [model.solve("cost", h=0, time_limit=TL) for _ in range(3)]
            hard = hard_runs[0]
            rec["hard"] = {k: hard.get(k) for k in ("status", "cost", "bystander_changes", "post_degree")}
            rec["hard"]["median_s"] = round(median(r["seconds"] for r in hard_runs), 3)
            hd = model.solve("changes", cost_cap=c_loc, time_limit=TL)
            rec["h_dagger"] = {k: hd.get(k) for k in ("status", "objective", "lower_bound", "cost", "bystander_changes", "seconds")}
            hm = model.solve("changes", time_limit=TL)
            rec["h_min"] = {k: hm.get(k) for k in ("status", "objective", "lower_bound", "cost", "bystander_changes", "seconds")}
            if hm.get("objective") is not None:
                ch = model.solve("cost", h=hm["objective"], time_limit=TL)
                rec["cost_at_h_min"] = {k: ch.get(k) for k in ("status", "cost", "lower_bound", "bystander_changes", "seconds")}
            rows.append(rec)
            print(kind, a, b, target.value, "c_loc", c_loc, "default", rec["default"]["bystander_changes"],
                  "h_dagger", rec["h_dagger"].get("objective"), rec["h_dagger"].get("status"), "lb", rec["h_dagger"].get("lower_bound"),
                  "hard", rec["hard"]["status"], rec["hard"].get("cost"),
                  "h_min", rec["h_min"].get("objective"), rec["h_min"].get("status"), "lb", rec["h_min"].get("lower_bound"),
                  "cost@hmin", rec.get("cost_at_h_min", {}).get("cost"), rec.get("cost_at_h_min", {}).get("status"),
                  "t_hard", rec["hard"]["median_s"], flush=True)
    return rows


def frontier(st, beta, alpha, a, b):
    out = {}
    for target in (Region.AR, Region.NR):
        status, c_loc, _ = local_plan(st, a, b, beta, alpha, target)
        model = SafeBudgetModel(st, a, b, beta, alpha, target)
        hd_r = model.solve("changes", cost_cap=c_loc, time_limit=TL)
        hm_r = model.solve("changes", time_limit=TL)
        hd, hm = hd_r["objective"], hm_r["objective"]
        if hd is None or hm is None:
            out[target.value] = {"c_loc": c_loc, "h_dagger": hd, "h_min": hm, "points": []}
            continue
        hs = sorted({round(hm + i * (hd - hm) / 5) for i in range(6)})
        pts = []
        for h in hs:
            r = model.solve("cost", h=h, time_limit=TL)
            pts.append({"h": h, "status": r["status"], "cost": r.get("cost"), "lower_bound": r.get("lower_bound"),
                        "bystander_changes": r.get("bystander_changes")})
            print("  frontier", a, b, target.value, h, r["status"], r.get("cost"), flush=True)
        out[target.value] = {"c_loc": c_loc, "h_dagger": hd, "h_dagger_status": hd_r["status"], "h_min": hm,
                             "h_min_status": hm_r["status"], "points": pts}
    return out


def main():
    import sys
    wanted = sys.argv[1:] or ["uci", "unga"]
    t0 = time.time()
    report = {"note": __doc__.strip().splitlines()[0], "time_limit_s": TL}
    for ds, name, running in (("uci", "uci_1984_neutral", None), ("unga", "unga_2020_2025_v5_neutral", ("NIC", "USA"))):
        if ds not in wanted:
            continue
        st = SituationTable.load(PROC / name)
        degs = T.exact_pairwise_degrees(st, missing_policy="error", skip_empty_pairs=False)
        q = T.quantile_thresholds(degs, lower_quantile="1/3", upper_quantile="9/10")
        beta, alpha = q.beta, q.alpha
        pairs, n_cr = select_pairs(st, alpha, running)
        print("==", ds, beta, alpha, "CR pairs", n_cr, pairs, flush=True)
        rep = {"thresholds": {"beta": str(beta), "alpha": str(alpha), "region_counts": q.region_counts},
               "n_agents": st.n_agents, "n_issues": st.n_issues, "n_cr_pairs": n_cr,
               "pairs": [list(p) for p in pairs], "rows": study(st, beta, alpha, pairs)}
        if running:
            rep["frontier_running_pair"] = frontier(st, beta, alpha, *running)
        report[ds] = rep
        out = OUT / f"safe_matched_{ds}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    report["wall_seconds"] = round(time.time() - t0, 1)
    for ds in wanted:
        (OUT / f"safe_matched_{ds}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", wanted, report["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
