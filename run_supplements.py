"""Supplementary analyses and witness verification.

Usage: run_supplements.py [stage ...]   (default: all stages, in the order below)

Stages:
  timing_stats   Add UnitModNR (exact O(m) equal-weight NR) to timing_results.json and
                 add ILP (NR) + UnitModNR to stats_results.json R1_issue_count.
                 Run after run_timing.py and run_stats.py.
  uci_binary     Compare binary (-1, +1) vs ternary (-1, 0, +1) modification menus for
                 UCI neutrality feasibility & cardinality across all 9,522 CR pairs and samples.
  cost_hard      Correlated knapsack-overshoot benchmark (30 instances, m=60) and large-weight
                 span benchmark (20 instances, m=100, w in [1, 10^7]).
  unga_salience  Non-uniform empirical salience weights w_t = 1 + n_no(t) + n_abstain(t) on
                 UNGA 2020-2025 mask table (NIC-USA and sampled CR pairs).
  safe_unga      Fix CAN-PRK AR cost@h_min (warm cost_cap=410), write explicit NIC-USA witness
                 file safe_witness_nic_usa.json (audited over all 18,527 pairs), compute
                 side-swap / 20-seed random support distributions, NIC-USA balanced-concession
                 Safe test, and mask-policy Safe evaluation on the 10 UNGA pairs.
  safe_uci       Re-solve, once at 120 s, every UCI matched Safe h_dagger / h_min solve that
                 did not prove optimality in the 60 s first pass of run_safe_matched.py; keep
                 the better incumbent and the larger proven lower bound.
  closed_form_lp UnitModNR agreement with GridDP/ILP on the plan-structure samples and on all
                 conflict pairs; exact LP lower-bound overhead and Cost-FPTAS without the LP
                 bound on the cost-sensitive pairs; side/support distributions of equal-cost
                 neutrality plans for the 10 matched UNGA pairs.

Outputs:
  results/supplements.json
  results/safe_witness_nic_usa.json
  (also updates results/timing_results.json, results/stats_results.json,
   results/safe_matched_unga.json, results/safe_matched_uci.json)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import random
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from mcie import baselines as B
from mcie import thresholds as T
from mcie.model import (
    PairInstance,
    Region,
    SituationTable,
    classify_degree,
    exact_rational_weights,
    integerize_weights,
)
from mcie.solvers import (
    SolveStatus,
    solve_cost_dp,
    solve_cost_fptas,
    solve_greedy_flip,
    solve_grid_dp,
    solve_pair_ilp,
    solve_unit_mod_nr,
)
from mcie.solvers.safe_budget import SafeBudgetModel

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results"
sys.path.insert(0, str(ROOT))

import run_baselines as RB  # noqa: E402
import run_extended as RE  # noqa: E402
import run_safe_matched as RSM  # noqa: E402
import run_scaling as RS  # noqa: E402
import run_stats as RSTAT  # noqa: E402
import run_structure as RSTR  # noqa: E402
import run_timing as RT  # noqa: E402


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- 1. timing_stats
def stage_timing_stats() -> dict:
    print("== Stage: timing_stats ==", flush=True)
    timing_path = OUT / "timing_results.json"
    timing = _load_json(timing_path)
    summary_out = {}
    for ds, name in (("unga", "unga_2020_2025_v5_mask"), ("uci", "uci_1984_mask")):
        st = SituationTable.load(PROC / name)
        summary_out[ds] = {}
        for regime in ("quantile", "illustrative"):
            block = timing[ds][regime]
            beta = Fraction(block["thresholds"]["beta"])
            alpha = Fraction(block["thresholds"]["alpha"])
            meds, riqrs = [], []
            agrees = 0
            for rec in block["rows"]:
                pair = st.pair(rec["a"], rec["b"], missing_policy="exclude")
                ts = []
                statuses, objs = set(), set()
                for _ in range(RT.REPS):
                    t0 = time.perf_counter()
                    res = solve_unit_mod_nr(pair, beta=beta, alpha=alpha)
                    ts.append(time.perf_counter() - t0)
                    statuses.add(res.status.value)
                    objs.add(str(res.objective_value))
                q1, med, q3 = RT.quart(ts)
                rec["solvers"]["UnitModNR_NR"] = {
                    "status": sorted(statuses),
                    "objective": sorted(objs),
                    "median_s": med,
                    "q1_s": q1,
                    "q3_s": q3,
                    "min_s": min(ts),
                    "max_s": max(ts),
                }
                agree = (
                    objs == set(rec["solvers"]["GridDP_NR"]["objective"])
                    and objs == set(rec["solvers"]["ILP_NR"]["objective"])
                )
                rec["agree_UnitModNR"] = agree
                agrees += int(agree)
                meds.append(med)
                riqrs.append((q3 - q1) / med if med > 0 else 0.0)
            q1, med, q3 = RT.quart(meds)
            block["summary"]["agree_UnitModNR"] = agrees
            block["summary"]["UnitModNR_NR"] = {
                "median_of_pair_medians_s": round(med, 6),
                "q1_s": round(q1, 6),
                "q3_s": round(q3, 6),
                "max_pair_median_s": round(max(meds), 6),
                "median_within_pair_rel_iqr": round(median(riqrs), 4),
            }
            summary_out[ds][regime] = {
                "agree_UnitModNR": agrees,
                "UnitModNR_ms": round(med * 1000, 4),
                "UnitModNR_iqr_ms": round((q3 - q1) * 1000, 4),
                "UnitModNR_max_ms": round(max(meds) * 1000, 4),
            }
            print("  timing", ds, regime, summary_out[ds][regime], flush=True)
    _save_json(timing_path, timing)

    stats_path = OUT / "stats_results.json"
    stats = _load_json(stats_path)
    for row in stats["R1_issue_count"]:
        m = int(row["m"])
        p = RS.synth_pair(m)
        ilp_nr, _ = RSTAT.reps_ms(
            lambda: solve_pair_ilp(p, target="NR", beta=RSTAT.BETA, alpha=RSTAT.ALPHA, operators=("mod",)),
            10,
        )
        um_nr, _ = RSTAT.reps_ms(
            lambda: solve_unit_mod_nr(p, beta=RSTAT.BETA, alpha=RSTAT.ALPHA),
            10,
        )
        row["ilp_nr_ms"] = ilp_nr
        row["unit_mod_nr_ms"] = um_nr
        print("  R1 NR", m, "ILP_NR:", ilp_nr["median"], "UnitModNR:", um_nr["median"], flush=True)
    r1rows = stats["R1_issue_count"]
    stats["loglog_slopes"]["ilp_nr_in_m"] = RSTAT.slope_with_ci(
        [r["m"] for r in r1rows], [r["ilp_nr_ms"]["median"] for r in r1rows]
    )
    stats["loglog_slopes"]["unit_mod_nr_in_m"] = RSTAT.slope_with_ci(
        [r["m"] for r in r1rows], [r["unit_mod_nr_ms"]["median"] for r in r1rows]
    )
    _save_json(stats_path, stats)
    summary_out["R1_slopes"] = {
        "ilp_nr_in_m": stats["loglog_slopes"]["ilp_nr_in_m"],
        "unit_mod_nr_in_m": stats["loglog_slopes"]["unit_mod_nr_in_m"],
    }
    return summary_out


# --------------------------------------------------------------------------- 2. uci_binary
def stage_uci_binary() -> dict:
    print("== Stage: uci_binary ==", flush=True)
    st = SituationTable.load(PROC / "uci_1984_mask")
    degs = T.exact_pairwise_degrees(st, missing_policy="exclude", skip_empty_pairs=True)
    qt = T.quantile_thresholds(degs, lower_quantile="1/3", upper_quantile="9/10")
    beta, alpha = qt.beta, qt.alpha
    ids = list(st.agent_ids)
    all_cr = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            try:
                pair = st.pair(a, b, missing_policy="exclude")
            except ValueError:
                continue
            if pair.exact_degree() >= alpha:
                all_cr.append((a, b, pair))

    def eval_pairs(pair_list):
        t_ok = b_ok = agree_both = 0
        m_one_infeas = []
        for a, b, pair in pair_list:
            rt = solve_unit_mod_nr(pair, beta=beta, alpha=alpha, allowed_mod_ratings=(-1, 0, 1))
            rb = solve_unit_mod_nr(pair, beta=beta, alpha=alpha, allowed_mod_ratings=(-1, 1))
            if rt.status == SolveStatus.OPTIMAL:
                t_ok += 1
            if rb.status == SolveStatus.OPTIMAL:
                b_ok += 1
            if rt.status == SolveStatus.OPTIMAL and rb.status == SolveStatus.OPTIMAL:
                if rt.objective_value == rb.objective_value:
                    agree_both += 1
            elif rb.status == SolveStatus.INFEASIBLE:
                m_one_infeas.append({"a": a, "b": b, "m": len(pair.issue_ids)})
        return {
            "total_cr": len(pair_list),
            "ternary_feasible": t_ok,
            "binary_feasible": b_ok,
            "binary_infeasible": len(pair_list) - b_ok,
            "equal_optimum_on_both_feasible": agree_both,
            "infeasible_m_counts": dict(Counter(x["m"] for x in m_one_infeas)),
            "infeasible_examples": m_one_infeas[:5],
        }

    s149_keys = set(RE.sample_cr(st, alpha, "exclude", n_strata=75, n_random=75, seed=23))
    s40_keys = {(a, b) for a, b, _, _ in RB.sample_pairs(
        [(a, b, p.exact_degree()) for a, b, p in all_cr], n_strata=20, n_random=20, seed=17
    )}
    # Check rep_0112--rep_0184 (overshoot case in Section 5.5) under binary menu
    p_over = st.pair("rep_0112", "rep_0184", missing_policy="exclude")
    r_over_bin = solve_unit_mod_nr(p_over, beta=beta, alpha=alpha, allowed_mod_ratings=(-1, 1))
    r_over_tern = solve_unit_mod_nr(p_over, beta=beta, alpha=alpha, allowed_mod_ratings=(-1, 0, 1))

    out = {
        "thresholds": {"beta": str(beta), "alpha": str(alpha)},
        "all_cr": eval_pairs(all_cr),
        "sample_149": eval_pairs([x for x in all_cr if (x[0], x[1]) in s149_keys]),
        "sample_40": eval_pairs([x for x in all_cr if (x[0], x[1]) in s40_keys]),
        "overshoot_pair_rep_0112_rep_0184": {
            "m": len(p_over.issue_ids),
            "D0": str(p_over.exact_degree()),
            "ternary_nr_status": r_over_tern.status.value,
            "ternary_nr_k": int(r_over_tern.objective_value) if r_over_tern.objective_value is not None else None,
            "binary_nr_status": r_over_bin.status.value,
            "binary_nr_k": int(r_over_bin.objective_value) if r_over_bin.objective_value is not None else None,
        },
    }
    print("  uci_binary:", json.dumps(out, indent=1), flush=True)
    return out


# --------------------------------------------------------------------------- 3. cost_hard
def stage_cost_hard() -> dict:
    print("== Stage: cost_hard ==", flush=True)
    beta, alpha = Fraction(1, 4), Fraction(3, 4)

    # A. Correlated knapsack-overshoot instances (30 instances, m=60)
    corr_rows = []
    for seed in range(30):
        rng = random.Random(3000 + seed)
        # 20 core issues (w in 150..160, cost ~ 50), 1 giant issue (w ~ 1000, cost ~ 999),
        # 39 small filler issues (w=1, cost=2). Giant has higher g/c than small (1.001 vs 0.50),
        # so cost-ratio picks the 20 core issues then overshoots by ~980 via the giant item.
        w_core = [rng.randint(150, 160) for _ in range(20)]
        c_core = [Fraction(45 + rng.randint(0, 8)) for _ in range(20)]
        w_giant = sum(w_core) // 3
        c_giant = Fraction(w_giant - 1)
        w_small = [1] * 39
        c_small = [Fraction(2)] * 39
        weights = w_core + [w_giant] + w_small
        costs = c_core + [c_giant] + c_small
        m = len(weights)
        p = PairInstance(
            "a", "b", tuple(f"i{i}" for i in range(m)),
            np.ones(m, dtype=np.int8), -np.ones(m, dtype=np.int8),
            np.asarray(weights, dtype=np.int64), np.arange(m),
        )
        dp = solve_cost_dp(p, beta=beta, alpha=alpha, operators=("mod",), issue_costs=costs)
        ilp = solve_pair_ilp(p, target="AR", beta=beta, alpha=alpha, operators=("mod",), issue_costs=costs)
        assert dp.status == ilp.status == SolveStatus.OPTIMAL and dp.objective_value == ilp.objective_value
        opt = dp.objective_value
        zh = B.zhai_cost_ratio(p, beta=beta, alpha=alpha, target="AR", issue_costs=costs)
        csr = B.conflict_score_ranking(p, beta=beta, alpha=alpha, target="AR", issue_costs=costs)
        rec = {
            "seed": seed,
            "opt": float(opt),
            "zhai_ratio": float(zh.cost / opt),
            "csr_ratio": float(csr.cost / opt),
            "fptas": {},
        }
        for eps in (Fraction(1, 2), Fraction(1, 4), Fraction(1, 10)):
            fp = solve_cost_fptas(p, beta=beta, alpha=alpha, eps=eps, operators=("mod",), issue_costs=costs)
            assert fp.status.is_feasible and opt <= fp.objective_value <= (1 + eps) * opt
            rec["fptas"][str(eps)] = float(fp.objective_value / opt)
        corr_rows.append(rec)

    def _stats_list(xs):
        return {
            "mean": round(mean(xs), 4),
            "sd": round(stdev(xs), 4) if len(xs) > 1 else 0.0,
            "median": round(median(xs), 4),
            "min": round(min(xs), 4),
            "max": round(max(xs), 4),
        }

    corr_summary = {
        "n_instances": len(corr_rows),
        "m": 60,
        "zhai_cost_ratio": _stats_list([r["zhai_ratio"] for r in corr_rows]),
        "csr_cost_ratio": _stats_list([r["csr_ratio"] for r in corr_rows]),
        "fptas": {
            str(eps): {
                **_stats_list([r["fptas"][str(eps)] for r in corr_rows]),
                "exact_hits": sum(1 for r in corr_rows if abs(r["fptas"][str(eps)] - 1.0) < 1e-12),
            }
            for eps in (Fraction(1, 2), Fraction(1, 4), Fraction(1, 10))
        },
    }

    # B. Large-weight span instances (20 instances, m=100, w_t in [1, 10^7])
    large_rows = []
    for seed in range(20):
        rng = random.Random(4000 + seed)
        m = 100
        a = [rng.choice((-1, 0, 1)) for _ in range(m)]
        b = [-x if rng.random() < 0.85 else rng.choice((-1, 0, 1)) for x in a]
        w = [rng.randint(1, 10_000_000) for _ in range(m)]
        c = [Fraction(rng.randint(1, 20)) for _ in range(m)]
        p = PairInstance("a", "b", tuple(f"i{i}" for i in range(m)),
                         np.asarray(a, dtype=np.int8), np.asarray(b, dtype=np.int8),
                         np.asarray(w, dtype=np.int64), np.arange(m))
        if p.exact_degree() < alpha:
            b = [-x if x != 0 else 1 for x in a]
            a = [x if x != 0 else -1 for x in a]
            p = PairInstance("a", "b", tuple(f"i{i}" for i in range(m)),
                             np.asarray(a, dtype=np.int8), np.asarray(b, dtype=np.int8),
                             np.asarray(w, dtype=np.int64), np.arange(m))
        dp = solve_cost_dp(p, beta=beta, alpha=alpha, operators=("mod",), issue_costs=c)
        t0 = time.perf_counter()
        ilp = solve_pair_ilp(
            p, target="AR", beta=beta, alpha=alpha, operators=("mod",),
            issue_costs=c, max_scaled_weight=10**10,
        )
        t_ilp_ms = (time.perf_counter() - t0) * 1000
        assert dp.status == SolveStatus.RESOURCE_LIMIT
        assert ilp.status == SolveStatus.OPTIMAL
        opt = ilp.objective_value
        rec = {"seed": seed, "H": int(sum(w)), "dp_status": dp.status.value, "ilp_ms": round(t_ilp_ms, 3), "fptas": {}}
        for eps in (Fraction(1, 2), Fraction(1, 4), Fraction(1, 10)):
            t1 = time.perf_counter()
            fp = solve_cost_fptas(p, beta=beta, alpha=alpha, eps=eps, operators=("mod",), issue_costs=c)
            t_fp_ms = (time.perf_counter() - t1) * 1000
            assert fp.status.is_feasible and opt <= fp.objective_value <= (1 + eps) * opt
            rec["fptas"][str(eps)] = {
                "ratio": float(fp.objective_value / opt),
                "ms": round(t_fp_ms, 3),
                "exact": fp.objective_value == opt,
            }
        large_rows.append(rec)

    large_summary = {
        "n_instances": len(large_rows),
        "m": 100,
        "H_min": min(r["H"] for r in large_rows),
        "H_max": max(r["H"] for r in large_rows),
        "dp_resource_limit_count": sum(1 for r in large_rows if r["dp_status"] == "RESOURCE_LIMIT"),
        "ilp_median_ms": round(median(r["ilp_ms"] for r in large_rows), 3),
        "fptas": {
            str(eps): {
                "exact_hits": sum(1 for r in large_rows if r["fptas"][str(eps)]["exact"]),
                "max_ratio": round(max(r["fptas"][str(eps)]["ratio"] for r in large_rows), 5),
                "median_ms": round(median(r["fptas"][str(eps)]["ms"] for r in large_rows), 3),
            }
            for eps in (Fraction(1, 2), Fraction(1, 4), Fraction(1, 10))
        },
    }
    out = {"correlated_overshoot": corr_summary, "large_weight_span": large_summary}
    print("  cost_hard:", json.dumps(out, indent=1), flush=True)
    return out


# --------------------------------------------------------------------------- 4. unga_salience
def _fast_weighted_structure(pair: PairInstance, beta: Fraction, alpha: Fraction) -> dict:
    """Fast O(m log m) Proposition-13 diagnostics for weighted pairs; skips exponential enumeration."""
    bw = integerize_weights(pair.weights)
    d2 = pair.doubled_distances
    m = len(pair.issue_ids)
    gains_all = [Fraction(int(bw[t]) * int(d2[t]), 2) for t in range(m)]
    W = sum(int(x) for x in bw)
    theta = sum(gains_all) - beta * W
    gf = solve_greedy_flip(pair, beta=beta, alpha=alpha, operators=("mod",))
    k = int(gf.objective_value)
    pos = sorted((g for g in gains_all if g > 0), reverse=True)
    S_k = sum(pos[:k])
    g_next = pos[k] if k < len(pos) else Fraction(0)
    unique = not (k < len(pos) and S_k - pos[k - 1] + g_next >= theta)
    core = sum(1 for g in pos[:k] if S_k - g + g_next < theta)
    n_supp = RSTR.count_min_supports(pos, k, theta, cap_states=50_000) if len(set(pos)) <= 6 else None
    return {
        "m": m,
        "k_star": k,
        "frac_touched": k / m,
        "unique_support": unique,
        "n_min_supports": str(n_supp) if n_supp is not None else None,
        "log10_n_min_supports": math.log10(n_supp) if (n_supp is not None and n_supp > 0) else None,
        "necessary_core": core,
        "core_frac_of_k": core / k if k else 0.0,
    }


def stage_unga_salience() -> dict:
    print("== Stage: unga_salience ==", flush=True)
    st_base = SituationTable.load(PROC / "unga_2020_2025_v5_mask")
    # Empirical salience weight per resolution: 1 + count(N) + count(A) among observed votes.
    R, O = st_base.ratings, st_base.observed
    n_no = ((R == -1) & O).sum(axis=0)
    n_ab = ((R == 0) & O).sum(axis=0)
    salience_w = (1 + n_no + n_ab).astype(np.int64)

    st_w = SituationTable(
        name="unga_2020_2025_v5_mask_salience",
        ratings=R.copy(),
        observed=O.copy(),
        agent_ids=st_base.agent_ids,
        issue_ids=st_base.issue_ids,
        weights=salience_w,
        agent_metadata=st_base.agent_metadata,
        issue_metadata=st_base.issue_metadata,
    )
    degs = T.exact_pairwise_degrees(st_w, missing_policy="exclude", skip_empty_pairs=True)
    qt = T.quantile_thresholds(degs, lower_quantile="1/3", upper_quantile="9/10")
    beta, alpha = qt.beta, qt.alpha

    # Running pair NIC-USA
    nic_usa_w = st_w.pair("NIC", "USA", missing_policy="exclude")
    nic_usa_unw = st_base.pair("NIC", "USA", missing_policy="exclude")
    qt_unw = T.quantile_thresholds(
        T.exact_pairwise_degrees(st_base, missing_policy="exclude", skip_empty_pairs=True),
        lower_quantile="1/3", upper_quantile="9/10",
    )
    rec_unw = RSTR.structure(nic_usa_unw, qt_unw.beta, qt_unw.alpha)
    rec_w = _fast_weighted_structure(nic_usa_w, beta, alpha)
    ilp_ar_w = solve_pair_ilp(nic_usa_w, target="AR", beta=beta, alpha=alpha, operators=("mod",))
    # For weighted NR on NIC-USA, H ~ 32,000, so compare ILP (fast) and GridDP check on a sample
    ilp_nr_w = solve_pair_ilp(nic_usa_w, target="NR", beta=beta, alpha=alpha, operators=("mod",))

    # Sample 38 seeded pairs from weighted CR pairs (seed 17, same stratification protocol)
    cr_w = RB.cr_pairs(st_w, alpha, "exclude")
    sample38 = RB.sample_pairs(cr_w, n_strata=20, n_random=20, seed=17)
    rows = []
    agree_ar = 0
    nr_check = []  # GridDP vs ILP (NR) cross-check on the first five weighted pairs
    for a, b, kind, d0 in sample38:
        pw = st_w.pair(a, b, missing_policy="exclude")
        gf = solve_greedy_flip(pw, beta=beta, alpha=alpha, operators=("mod",))
        ilp_ar = solve_pair_ilp(pw, target="AR", beta=beta, alpha=alpha, operators=("mod",))
        cd = solve_cost_dp(pw, beta=beta, alpha=alpha, operators=("mod",))
        ilp_nr = solve_pair_ilp(pw, target="NR", beta=beta, alpha=alpha, operators=("mod",))
        agree_ar += int(gf.objective_value == ilp_ar.objective_value == cd.objective_value)
        if len(rows) < 5:  # cross-check GridDP vs ILP on the first 5 weighted UNGA pairs
            gd = solve_grid_dp(pw, beta=beta, alpha=alpha, operators=("mod",), max_states=10_000_000)
            nr_check.append({
                "a": a, "b": b,
                "H": int(integerize_weights(pw.weights).sum()),
                "griddp_status": gd.status.value,
                "griddp_message": gd.message,
                "agrees_with_ilp": bool(gd.status == SolveStatus.OPTIMAL
                                        and gd.objective_value == ilp_nr.objective_value),
            })
        st_rec = _fast_weighted_structure(pw, beta, alpha)
        rows.append({
            "a": a, "b": b, "m": len(pw.issue_ids),
            "k_AR": int(gf.objective_value),
            "share_AR": int(gf.objective_value) / len(pw.issue_ids),
            "k_NR": int(ilp_nr.objective_value),
            "share_NR": int(ilp_nr.objective_value) / len(pw.issue_ids),
            "forced_frac": st_rec.get("core_frac_of_k"),
            "unique_support": st_rec.get("unique_support"),
            "log10_supports": st_rec.get("log10_n_min_supports"),
        })

    out = {
        "weight_definition": "1 + n_no + n_abstain",
        "weight_min": int(salience_w.min()),
        "weight_median": float(np.median(salience_w)),
        "weight_max": int(salience_w.max()),
        "thresholds": {"beta": str(beta), "alpha": str(alpha), "region_counts": qt.region_counts},
        "nic_usa_unweighted": {
            "k_AR": rec_unw["k_star"], "m": rec_unw["m"], "share_AR": round(rec_unw["frac_touched"], 4),
            "log10_supports": round(rec_unw["log10_n_min_supports"], 2),
            "forced_issues": rec_unw["necessary_core"],
        },
        "nic_usa_salience": {
            "D0": float(nic_usa_w.exact_degree()),
            "k_AR": rec_w["k_star"], "m": rec_w["m"], "share_AR": round(rec_w["frac_touched"], 4),
            "ilp_AR": int(ilp_ar_w.objective_value),
            "k_NR_ilp": int(ilp_nr_w.objective_value),
            "unique_support": rec_w["unique_support"],
            "n_min_supports": rec_w["n_min_supports"],
            "log10_supports": round(rec_w["log10_n_min_supports"], 4) if rec_w["log10_n_min_supports"] is not None else None,
            "forced_issues": rec_w["necessary_core"],
            "forced_frac": round(rec_w["core_frac_of_k"], 4),
        },
        "sample_summary": {
            "n_pairs": len(rows),
            "ar_greedy_costdp_ilp_agree": agree_ar,
            "nr_solver_of_record": "ILP",
            "nr_griddp_checked": len(nr_check),
            "nr_griddp_solved": sum(1 for r in nr_check if r["griddp_status"] == SolveStatus.OPTIMAL.value),
            "nr_griddp_agree_with_ilp": sum(1 for r in nr_check if r["agrees_with_ilp"]),
            "nr_griddp_crosscheck": nr_check,
            "median_share_AR": round(median(r["share_AR"] for r in rows), 4),
            "median_share_NR": round(median(r["share_NR"] for r in rows), 4),
            "median_forced_frac": round(median(r["forced_frac"] for r in rows), 4),
            "unique_support_count": sum(1 for r in rows if r["unique_support"]),
            "log10_supports_computed": sum(1 for r in rows if r["log10_supports"] is not None),
            "median_log10_supports": round(median(r["log10_supports"] for r in rows if r["log10_supports"] is not None), 2)
            if any(r["log10_supports"] is not None for r in rows) else None,
        },
    }
    print("  unga_salience:", json.dumps(out, indent=1), flush=True)
    return out


# --------------------------------------------------------------------------- 5. safe_unga
def _solve_mask_pair(args):
    a, b, tgt_val, beta, alpha, tl = args
    st = SituationTable.load(PROC / "unga_2020_2025_v5_mask")
    pair = st.pair(a, b, missing_policy="exclude")
    target = Region(tgt_val)
    if target == Region.AR:
        res = solve_greedy_flip(pair, beta=beta, alpha=alpha, operators=("mod",))
    else:
        res = solve_grid_dp(pair, beta=beta, alpha=alpha, operators=("mod",), max_states=2_000_000)
    ia, ib = st.agent_index(a), st.agent_index(b)
    acts = [
        (int(pair.source_issue_indices[act.issue_index]), ia if act.metadata.get("changed_side") == "a" else ib,
         int(act.metadata["new_rating"]))
        for act in res.plan
    ]
    model = SafeBudgetModel(st, a, b, beta, alpha, target, missing_policy="exclude")
    dflt = model.evaluate(acts, audit_all=True)
    hard = model.solve("cost", h=0, time_limit=tl)
    hd = model.solve("changes", cost_cap=int(res.objective_value), h=dflt["bystander_changes"], time_limit=tl)
    return {
        "a": a, "b": b, "target": tgt_val, "m_pair": len(pair.issue_ids),
        "c_loc": int(res.objective_value),
        "default_changes": dflt["bystander_changes"],
        "hard_status": hard["status"], "hard_cost": hard.get("cost"),
        "h_dagger": hd.get("objective"), "h_dagger_status": hd["status"], "h_dagger_lb": hd.get("lower_bound"),
        "unclassified_incident": model.size["unclassified_incident_pairs"],
    }


def stage_safe_unga() -> dict:
    print("== Stage: safe_unga ==", flush=True)
    unga_path = OUT / "safe_matched_unga.json"
    unga_doc = _load_json(unga_path)
    st = SituationTable.load(PROC / "unga_2020_2025_v5_neutral")
    beta = Fraction(unga_doc["unga"]["thresholds"]["beta"])
    alpha = Fraction(unga_doc["unga"]["thresholds"]["alpha"])

    # 5A. Fix CAN-PRK AR cost_at_h_min (h=37, known feasible witness cost=410 from h_min)
    can_row = next(r for r in unga_doc["unga"]["rows"] if r["a"] == "CAN" and r["b"] == "PRK" and r["target"] == "AR")
    if can_row["cost_at_h_min"].get("status") not in ("OPTIMAL", "TIME_LIMIT_FEASIBLE", "TIME_LIMIT_UPPER_BOUND"):
        m_can = SafeBudgetModel(st, "CAN", "PRK", beta, alpha, Region.AR)
        can_res = m_can.solve("cost", h=37, cost_cap=410, time_limit=120)
        print("  CAN-PRK AR cost@h=37 with cap=410:", can_res["status"], can_res.get("cost"), "lb:", can_res.get("lower_bound"), flush=True)
        if can_res["status"] in ("OPTIMAL", "TIME_LIMIT_FEASIBLE"):
            can_row["cost_at_h_min"] = {k: can_res.get(k) for k in ("status", "cost", "lower_bound", "bystander_changes", "seconds")}
        else:
            can_row["cost_at_h_min"] = {
                "status": "TIME_LIMIT_UPPER_BOUND",
                "cost": int(can_row["h_min"]["cost"]),
                "lower_bound": can_res.get("lower_bound") or int(can_row["c_loc"]),
                "bystander_changes": int(can_row["h_min"]["objective"]),
                "seconds": round(can_res["seconds"], 3),
                "source": "h_min witness (verified feasible at cost 410); cost_cap<=410 MILP timed out without improvement",
            }
        _save_json(unga_path, unga_doc)

    # 5B. Explicit witness file for NIC-USA (AR & NR) audited over all 18,527 pairs
    witness = {
        "pair": ["NIC", "USA"],
        "table": "unga_2020_2025_v5_neutral",
        "thresholds": {"beta": str(beta), "alpha": str(alpha)},
    }
    bal_summary = {}
    for tgt, h_opt, c_opt in ((Region.AR, 41, 445), (Region.NR, 1, 301)):
        m_nic = SafeBudgetModel(st, "NIC", "USA", beta, alpha, tgt)
        sol = m_nic.solve("cost", h=h_opt, cost_cap=c_opt, time_limit=300)
        assert sol["status"] in ("OPTIMAL", "TIME_LIMIT_FEASIBLE")
        raw_acts = [(a["issue_index"], a["agent_index"], a["new_rating"]) for a in sol["actions"]]
        audit = m_nic.evaluate(raw_acts, audit_all=True)
        witness[tgt.value] = {
            "status": sol["status"],
            "cost": sol["cost"],
            "post_degree": audit["post_degree"],
            "post_region": audit["post_region"],
            "bystander_changes": audit["bystander_changes"],
            "full_table_audited_bystanders": audit["full_table_audited_bystanders"],
            "full_table_bystander_changes": audit["full_table_bystander_changes"],
            "sides": dict(Counter(a["agent_id"] for a in sol["actions"])),
            "actions": sol["actions"],
        }
        # Also test balanced concessions (|n_a - n_b| <= 1) at cost_cap=c_opt
        sol_bal = m_nic.solve("changes", cost_cap=c_opt, balance_concessions=True, time_limit=120)
        bal_summary[tgt.value] = {
            "c_loc": c_opt,
            "unconstrained_h_dagger": h_opt,
            "balanced_status": sol_bal["status"],
            "balanced_h_dagger": sol_bal.get("objective"),
            "balanced_lb": sol_bal.get("lower_bound"),
            "balanced_cost": sol_bal.get("cost"),
            "balanced_sides": dict(Counter(a["agent_id"] for a in sol_bal.get("actions", []))),
        }
    _save_json(OUT / "safe_witness_nic_usa.json", witness)
    print("  NIC-USA witness & balanced Safe:", json.dumps(bal_summary, indent=1), flush=True)

    # 5C. Side-swap + 20 random equal-cost minimum supports for AR across the 10 UNGA pairs
    seen = set()
    ten_pairs = []
    for r in unga_doc["unga"]["rows"]:
        if r["kind"] == "running" or (r["a"], r["b"]) in seen:
            continue
        seen.add((r["a"], r["b"]))
        ten_pairs.append((r["a"], r["b"]))
    swap_rows = []
    for p_idx, (a, b) in enumerate(ten_pairs):
        pair = st.pair(a, b, missing_policy="error")
        gf = solve_greedy_flip(pair, beta=beta, alpha=alpha, operators=("mod",))
        k_loc = int(gf.objective_value)
        ia, ib = st.agent_index(a), st.agent_index(b)
        m_safe = SafeBudgetModel(st, a, b, beta, alpha, Region.AR)

        def eval_support(indices, side_mode, rng_local=None):
            acts = []
            for t in indices:
                ra, rb = int(pair.attitudes_a[t]), int(pair.attitudes_b[t])
                if side_mode == "a":
                    acts.append((t, ia, rb))
                elif side_mode == "b":
                    acts.append((t, ib, ra))
                elif side_mode == "balanced":
                    who = ia if (len(acts) % 2 == 0) else ib
                    acts.append((t, who, rb if who == ia else ra))
                else:
                    who = ia if rng_local.random() < 0.5 else ib
                    acts.append((t, who, rb if who == ia else ra))
            return m_safe.evaluate(acts)["bystander_changes"]

        supp_default = [act.issue_index for act in gf.plan]
        d2 = pair.doubled_distances
        idx2 = list(np.flatnonzero(d2 == 2))
        idx1 = list(np.flatnonzero(d2 == 1))
        rng = random.Random(500 + p_idx)
        rand_chgs = []
        for _ in range(20):
            if k_loc <= len(idx2):
                chosen = rng.sample(idx2, k_loc)
            else:
                chosen = list(idx2) + rng.sample(idx1, k_loc - len(idx2))
            rand_chgs.append(eval_support(chosen, "random", rng))

        row_ref = next(r for r in unga_doc["unga"]["rows"] if r["a"] == a and r["b"] == b and r["target"] == "AR")
        swap_rows.append({
            "a": a, "b": b, "k_loc": k_loc,
            "default_a": eval_support(supp_default, "a"),
            "swapped_b": eval_support(supp_default, "b"),
            "balanced_support": eval_support(supp_default, "balanced"),
            "random_20_min": min(rand_chgs),
            "random_20_median": median(rand_chgs),
            "random_20_max": max(rand_chgs),
            "h_dagger": row_ref["h_dagger"]["objective"],
        })

    # 5D. Mask-policy Safe on the subset of the 10 UNGA pairs that are in CR under mask (AR & NR, 60s limit, parallelized)
    st_mask = SituationTable.load(PROC / "unga_2020_2025_v5_mask")
    qt_mask = T.quantile_thresholds(
        T.exact_pairwise_degrees(st_mask, missing_policy="exclude", skip_empty_pairs=True),
        lower_quantile="1/3", upper_quantile="9/10",
    )
    mask_cr_pairs = []
    mask_non_cr = []
    for a, b in ten_pairs:
        pm = st_mask.pair(a, b, missing_policy="exclude")
        dm = pm.exact_degree()
        reg = classify_degree(dm, qt_mask.beta, qt_mask.alpha)
        if reg == Region.CR:
            mask_cr_pairs.append((a, b))
        else:
            mask_non_cr.append({"a": a, "b": b, "D0_mask": str(dm), "D0_mask_float": round(float(dm), 4), "region_mask": reg.value})
    tasks = [
        (a, b, tgt, qt_mask.beta, qt_mask.alpha, 60)
        for a, b in mask_cr_pairs
        for tgt in ("AR", "NR")
    ]
    with ProcessPoolExecutor(max_workers=12) as ex:
        mask_rows = list(ex.map(_solve_mask_pair, tasks))

    return {
        "can_prk_ar_updated": next(r["cost_at_h_min"] for r in unga_doc["unga"]["rows"] if r["a"] == "CAN" and r["b"] == "PRK" and r["target"] == "AR"),
        "nic_usa_balanced_safe": bal_summary,
        "equal_cost_side_and_support_distribution": swap_rows,
        "mask_policy_safe_unga_10_pairs": {
            "thresholds": {"beta": str(qt_mask.beta), "alpha": str(qt_mask.alpha)},
            "time_limit_s": 60,
            "tested_cr_pairs": len(mask_cr_pairs),
            "non_cr_under_mask": mask_non_cr,
            "rows": mask_rows,
        },
    }


# --------------------------------------------------------------------------- 6. safe_uci
def _run_uci_subjob(args):
    a, b, tgt_val, beta, alpha, kind, cost_cap, h_cap, tl = args
    st = SituationTable.load(PROC / "uci_1984_neutral")
    model = SafeBudgetModel(st, a, b, beta, alpha, Region(tgt_val))
    obj_name = "cost" if kind == "ch" else "changes"
    sol = model.solve(obj_name, cost_cap=cost_cap, h=h_cap, time_limit=tl)
    keys = (
        ("status", "cost", "lower_bound", "bystander_changes", "seconds")
        if kind == "ch"
        else ("status", "objective", "lower_bound", "cost", "bystander_changes", "seconds")
    )
    return {
        "a": a,
        "b": b,
        "target": tgt_val,
        "kind": kind,
        "result": {k: sol.get(k) for k in keys},
    }


def _merge_changes_result(old: dict, new: dict, dflt_chg: int) -> dict:
    old_ok = old.get("objective") is not None and old["objective"] <= dflt_chg
    new_ok = new.get("objective") is not None and new["objective"] <= dflt_chg
    old_lb = old.get("lower_bound") or 0
    new_lb = new.get("lower_bound") or 0
    best_lb = max(old_lb, new_lb)
    if new_ok and (
        not old_ok
        or new.get("status") == "OPTIMAL"
        or new["objective"] < old["objective"]
    ):
        merged = dict(new)
        merged["lower_bound"] = best_lb if merged.get("status") != "OPTIMAL" else merged["objective"]
        return merged
    if old_ok:
        merged = dict(old)
        if merged.get("status") != "OPTIMAL":
            merged["lower_bound"] = best_lb
        return merged
    return dict(new)


def stage_safe_uci(tl: int = 120) -> dict:
    print(f"== Stage: safe_uci (tl={tl}s) ==", flush=True)
    uci_path = OUT / "safe_matched_uci.json"
    uci_doc = _load_json(uci_path)
    beta = Fraction(uci_doc["uci"]["thresholds"]["beta"])
    alpha = Fraction(uci_doc["uci"]["thresholds"]["alpha"])

    jobs = []
    for r in uci_doc["uci"]["rows"]:
        a, b, tgt = r["a"], r["b"], r["target"]
        dflt_chg = int(r["default"]["bystander_changes"])
        c_loc = int(r["c_loc"])
        hd = r["h_dagger"]
        hm = r["h_min"]
        hd_obj = hd.get("objective")
        hm_obj = hm.get("objective")
        if hd.get("status") != "OPTIMAL" or hd_obj is None or hd_obj > dflt_chg:
            h_cap = min(dflt_chg, hd_obj) if (hd_obj is not None and hd_obj <= dflt_chg) else dflt_chg
            jobs.append((a, b, tgt, beta, alpha, "hd", c_loc, h_cap, tl))
        if hm.get("status") != "OPTIMAL":
            cands = [dflt_chg]
            if hd_obj is not None:
                cands.append(hd_obj)
            if hm_obj is not None:
                cands.append(hm_obj)
            jobs.append((a, b, tgt, beta, alpha, "hm", None, min(cands), tl))

    print(f"  Running {len(jobs)} parallel UCI hd/hm sub-jobs at tl={tl}s across 12 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        sub_updates = list(ex.map(_run_uci_subjob, jobs))

    row_map = {(r["a"], r["b"], r["target"]): r for r in uci_doc["uci"]["rows"]}
    for u in sub_updates:
        r = row_map[(u["a"], u["b"], u["target"])]
        dflt_chg = int(r["default"]["bystander_changes"])
        field = "h_dagger" if u["kind"] == "hd" else "h_min"
        r[field] = _merge_changes_result(r[field], u["result"], dflt_chg)

    # Ensure h_min's incumbent upper bound never exceeds h_dagger's feasible witness
    for r in uci_doc["uci"]["rows"]:
        hd, hm = r["h_dagger"], r["h_min"]
        if (
            hm.get("status") != "OPTIMAL"
            and hd.get("objective") is not None
            and (hm.get("objective") is None or hd["objective"] < hm["objective"])
        ):
            hm["objective"] = hd["objective"]
            hm["bystander_changes"] = hd.get("bystander_changes")
            hm["cost"] = hd.get("cost")
            hm["status"] = "TIME_LIMIT_FEASIBLE"

    ch_jobs = []
    for r in uci_doc["uci"]["rows"]:
        hm = r["h_min"]
        ch = r.get("cost_at_h_min", {})
        if hm.get("status") == "OPTIMAL" and ch.get("status") != "OPTIMAL":
            ch_jobs.append((
                r["a"], r["b"], r["target"], beta, alpha, "ch",
                hm.get("cost"), hm["objective"], tl,
            ))
    if ch_jobs:
        print(f"  Running {len(ch_jobs)} parallel UCI cost@h_min sub-jobs at tl={tl}s...", flush=True)
        with ProcessPoolExecutor(max_workers=min(12, len(ch_jobs))) as ex:
            ch_updates = list(ex.map(_run_uci_subjob, ch_jobs))
        for u in ch_updates:
            r = row_map[(u["a"], u["b"], u["target"])]
            hm = r["h_min"]
            res = u["result"]
            if res.get("status") in ("OPTIMAL", "TIME_LIMIT_FEASIBLE"):
                r["cost_at_h_min"] = res
            elif hm.get("cost") is not None:
                r["cost_at_h_min"] = {
                    "status": "TIME_LIMIT_UPPER_BOUND",
                    "cost": int(hm["cost"]),
                    "lower_bound": res.get("lower_bound"),
                    "bystander_changes": int(hm["objective"]),
                    "seconds": res.get("seconds"),
                }

    # time_limit_s stays the first-pass limit written by run_safe_matched.py
    uci_doc["resolve_time_limit_s"] = tl
    uci_doc["resolve_rule"] = (
        "h_dagger and h_min solves without proven optimality in the first pass were re-solved "
        "once at resolve_time_limit_s; each entry keeps the better incumbent and the larger "
        "proven lower bound; cost_at_h_min is solved only where h_min is proven optimal"
    )
    _save_json(uci_path, uci_doc)
    return {
        "n_rows": len(uci_doc["uci"]["rows"]),
        "h_dagger_optimal": sum(1 for r in uci_doc["uci"]["rows"] if r["h_dagger"]["status"] == "OPTIMAL"),
        "h_min_optimal": sum(1 for r in uci_doc["uci"]["rows"] if r["h_min"]["status"] == "OPTIMAL"),
        "h_dagger_le_default": sum(
            1 for r in uci_doc["uci"]["rows"] if r["h_dagger"]["objective"] <= r["default"]["bystander_changes"]
        ),
        "h_dagger_changes_le_default": sum(
            1
            for r in uci_doc["uci"]["rows"]
            if (r["h_dagger"].get("bystander_changes") or r["h_dagger"]["objective"]) <= r["default"]["bystander_changes"]
        ),
    }


# --------------------------------------------------------------------------- 7. closed_form_lp
def _acts_for_sides(st, ia, ib, targets, sides):
    """(column, post doubled distance) targets -> (column, agent index, new rating) actions.

    ``sides[i]`` names the agent ('a' or 'b') whose rating moves on target i.  For a
    distance-reducing modification the new rating is unique.
    """
    acts = []
    for (col, post_d2), side in zip(targets, sides):
        ra, rb = int(st.ratings[ia, col]), int(st.ratings[ib, col])
        if side == "a":
            cands = [r for r in (-1, 0, 1) if r != ra and abs(r - rb) == post_d2]
            agent = ia
        else:
            cands = [r for r in (-1, 0, 1) if r != rb and abs(ra - r) == post_d2]
            agent = ib
        if len(cands) != 1:
            raise ValueError(f"ambiguous or impossible rating at column {col}: {cands}")
        acts.append((col, agent, cands[0]))
    return acts


def _closed_form_nr_sample(n_samples, k_loc, d2, m, alpha, rng):
    """Random minimum-cardinality NR targets on an equal-weight complete table.

    The doubled-distance sum must drop from S0 to u = ceil(2 m alpha) - 1 (Corollary on
    equal-weight unit-cost modification menus); full alignments of distance-1 issues
    are used first, one half step absorbs an odd drop, and distance-1/2 issues follow.
    """
    idx2 = [t for t in range(m) if d2[t] == 2]
    idx1 = [t for t in range(m) if d2[t] == 1]
    u = math.ceil(2 * m * alpha) - 1
    delta = sum(d2) - u
    n2 = len(idx2)
    k = -(-delta // 2) if delta <= 2 * n2 else delta - n2
    if k != k_loc:
        raise AssertionError(f"closed form k={k} differs from the local optimum {k_loc}")
    plans = []
    for _ in range(n_samples):
        if delta <= 2 * n2:
            chosen = rng.sample(idx2, k)
            targets = [(t, 0) for t in chosen]
            if delta % 2:
                targets[-1] = (targets[-1][0], 1)
        else:
            targets = [(t, 0) for t in idx2] + [(t, 0) for t in rng.sample(idx1, delta - n2)]
        plans.append(targets)
    return plans


def stage_closed_form_lp() -> dict:
    print("== Stage: closed_form_lp ==", flush=True)
    from mcie.solvers import cost_dp as CDP

    out: dict = {}

    # 7A. UnitModNR versus the stored GridDP and ILP NR optima, and on all conflict pairs
    extras = _load_json(OUT / "revision_extras.json")
    unit_full = {}
    for ds, name in (("unga", "unga_2020_2025_v5_mask"), ("uci", "uci_1984_mask")):
        st = SituationTable.load(PROC / name)
        beta = Fraction(extras[ds]["thresholds"]["beta"])
        alpha = Fraction(extras[ds]["thresholds"]["alpha"])
        rows = extras[ds]["E1"]["rows"]
        agree = 0
        for r in rows:
            pair = st.pair(r["a"], r["b"], missing_policy="exclude")
            um = solve_unit_mod_nr(pair, beta=beta, alpha=alpha)
            agree += int(um.status == SolveStatus.OPTIMAL
                         and int(um.objective_value) == int(r["k_NR"]) == int(r["k_NR_ilp"]))
        cr = RB.cr_pairs(st, alpha, "exclude")
        solve_s = 0.0
        feasible = 0
        for item in cr:
            pair = st.pair(item[0], item[1], missing_policy="exclude")
            t0 = time.perf_counter()
            um = solve_unit_mod_nr(pair, beta=beta, alpha=alpha)
            solve_s += time.perf_counter() - t0
            feasible += int(um.status == SolveStatus.OPTIMAL)
        unit_full[ds] = {
            "sample_agree_griddp_and_ilp": agree,
            "sample_pairs": len(rows),
            "all_cr_feasible": feasible,
            "all_cr_pairs": len(cr),
            "all_cr_total_solve_s": round(solve_s, 3),
        }
        print("  UnitModNR", ds, unit_full[ds], flush=True)
    out["unit_mod_nr_full"] = unit_full

    # 7B. Exact LP lower bound: overhead, and Cost-FPTAS (eta = 1/2) without it
    costdoc = _load_json(OUT / "costdp_results.json")
    half = Fraction(1, 2)
    lp_out = {}
    for ds, name in (("unga", "unga_2020_2025_v5_mask"), ("uci", "uci_1984_mask")):
        st = SituationTable.load(PROC / name)
        beta = Fraction(costdoc[ds]["thresholds"]["beta"])
        alpha = Fraction(costdoc[ds]["thresholds"]["alpha"])
        cr = RB.cr_pairs(st, alpha, "exclude")
        sampled = RB.sample_pairs(cr, n_strata=20, n_random=20, seed=17)
        lp_ms, nolp_ms, exact, ratios, nolp_failed = [], [], 0, [], 0
        # Without the LP bound, LB = U/m gives a table of about m^2/eta columns per layer,
        # which exceeds the default state limit on long UNGA agendas; raise it explicitly.
        nolp_max_states = 10**11
        for a, b, _kind, _d0 in sampled:
            pair = st.pair(a, b, missing_policy="exclude")
            ic = RB.issue_cost_vector(pair.issue_ids)
            _, items, demand = CDP._prepare(pair, beta, ("mod",), None, ic, True, 0, scale_weights=False)
            reps = []
            for _ in range(10):
                t0 = time.perf_counter()
                CDP._exact_lp_lower_bound(items, demand)
                reps.append((time.perf_counter() - t0) * 1000)
            lp_ms.append(median(reps))
            opt = solve_cost_dp(pair, beta=beta, alpha=alpha, operators=("mod",), issue_costs=ic).objective_value
            t0 = time.perf_counter()
            fp = solve_cost_fptas(pair, beta=beta, alpha=alpha, eps=half, operators=("mod",),
                                  issue_costs=ic, use_lp_bound=False, max_states=nolp_max_states)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if not fp.status.is_feasible:
                nolp_failed += 1
                continue
            nolp_ms.append(elapsed_ms)
            exact += int(fp.objective_value == opt)
            ratios.append(float(fp.objective_value / opt))
        q1, med, q3 = RT.quart(lp_ms)
        n1, nmed, n3 = RT.quart(nolp_ms)
        lp_out[ds] = {
            "n_pairs": len(sampled),
            "lp_median_ms": round(med, 3), "lp_iqr_ms": round(q3 - q1, 3), "lp_max_ms": round(max(lp_ms), 3),
            "nolp_eps_half_exact": exact, "nolp_eps_half_max_ratio": round(max(ratios), 4),
            "nolp_eps_half_median_ms": round(nmed, 2), "nolp_eps_half_iqr_ms": round(n3 - n1, 2),
            "nolp_runs_per_pair": 1,
            "nolp_max_states": nolp_max_states,
            "nolp_failed": nolp_failed,
        }
        print("  LP bound", ds, lp_out[ds], flush=True)
    out["lp_bound_overhead"] = lp_out

    # 7C. Equal-cost neutrality plans on the 10 matched UNGA pairs: default sides, swapped
    #     sides, alternating sides, and 20 seeded random minimum-cardinality plans
    unga_doc = _load_json(OUT / "safe_matched_unga.json")
    st = SituationTable.load(PROC / "unga_2020_2025_v5_neutral")
    beta = Fraction(unga_doc["unga"]["thresholds"]["beta"])
    alpha = Fraction(unga_doc["unga"]["thresholds"]["alpha"])
    seen, ten_pairs = set(), []
    for r in unga_doc["unga"]["rows"]:
        if r["kind"] == "running" or (r["a"], r["b"]) in seen:
            continue
        seen.add((r["a"], r["b"]))
        ten_pairs.append((r["a"], r["b"]))
    nr_rows = []
    for p_idx, (a, b) in enumerate(ten_pairs):
        status, k_loc, acts = RSM.local_plan(st, a, b, beta, alpha, Region.NR)
        if status != "OPTIMAL":
            raise RuntimeError(f"no local NR optimum for {a}-{b}")
        ia, ib = st.agent_index(a), st.agent_index(b)
        model = SafeBudgetModel(st, a, b, beta, alpha, Region.NR)
        targets, default_sides = [], []
        for col, agent, new in acts:
            other = ib if agent == ia else ia
            targets.append((col, abs(int(new) - int(st.ratings[other, col]))))
            default_sides.append("a" if agent == ia else "b")

        def changes(sides, tg=targets):
            res = model.evaluate(_acts_for_sides(st, ia, ib, tg, sides))
            if not res["target_reached"]:
                raise AssertionError(f"plan for {a}-{b} misses neutrality")
            return res["bystander_changes"]

        swapped = ["b" if s == "a" else "a" for s in default_sides]
        alternating = ["a" if i % 2 == 0 else "b" for i in range(len(targets))]
        pair = st.pair(a, b, missing_policy="error")
        rng = random.Random(700 + p_idx)
        rand = []
        for tg in _closed_form_nr_sample(20, k_loc, [int(x) for x in pair.doubled_distances],
                                         len(pair.issue_ids), alpha, rng):
            sides = ["a" if rng.random() < 0.5 else "b" for _ in tg]
            cols = [(int(pair.source_issue_indices[t]), d) for t, d in tg]
            rand.append(changes(sides, cols))
        row_ref = next(r for r in unga_doc["unga"]["rows"]
                       if r["a"] == a and r["b"] == b and r["target"] == "NR")
        nr_rows.append({
            "a": a, "b": b, "k_loc": k_loc,
            "default_sides": dict(Counter(default_sides)),
            "default": changes(default_sides),
            "swapped": changes(swapped),
            "alternating": changes(alternating),
            "random_20_min": min(rand), "random_20_median": median(rand), "random_20_max": max(rand),
            "h_dagger": row_ref["h_dagger"]["objective"],
        })
        print("  NR sides", nr_rows[-1], flush=True)
    out["equal_cost_side_and_support_nr"] = nr_rows
    return out


STAGES = ("timing_stats", "uci_binary", "cost_hard", "unga_salience", "safe_unga", "safe_uci", "closed_form_lp")


def main():
    wanted = sys.argv[1:] or list(STAGES)
    unknown = sorted(set(wanted) - set(STAGES))
    if unknown:
        raise SystemExit(f"unknown stages: {unknown}; choose from {list(STAGES)}")
    supp_path = OUT / "supplements.json"
    rep = _load_json(supp_path) if supp_path.exists() else {}
    t0 = time.time()
    if "timing_stats" in wanted:
        rep["timing_stats"] = stage_timing_stats()
    if "uci_binary" in wanted:
        rep["uci_binary"] = stage_uci_binary()
    if "cost_hard" in wanted:
        rep["cost_hard"] = stage_cost_hard()
    if "unga_salience" in wanted:
        rep["unga_salience"] = stage_unga_salience()
    if "safe_unga" in wanted:
        rep["safe_unga"] = stage_safe_unga()
    if "safe_uci" in wanted:
        rep["safe_uci"] = stage_safe_uci(tl=120)
    if "closed_form_lp" in wanted:
        rep["closed_form_lp"] = stage_closed_form_lp()
    rep["wall_seconds_last_run"] = round(time.time() - t0, 1)
    _save_json(supp_path, rep)
    print("WROTE", supp_path, "in", rep["wall_seconds_last_run"], "s", flush=True)


if __name__ == "__main__":
    main()
