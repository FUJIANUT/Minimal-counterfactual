"""Reproducible supplementary checks for:
1. Fixed-(1/3, 2/3) strong NP-completeness of hard MCIE-Safe alliance:
   - Theorem 14 (budget k) and Corollary 15 (unbounded cost with bystander z).
2. Exact rational Farkas dual certificates for all 34 infeasible hard-Safe instances
   (exported to results/farkas_certificates_34.json and verified in pure Fraction arithmetic).
3. Official FixedBandNR (Proposition 12) benchmark vs. ILP, plus heavy-issue and
   unreachable-distance counterexample checks.
4. Global issue-conflict ranking baseline (Liu et al., 2026 adaptation).
5. Paired 1,443-pair UNGA resolution-vs.-topic comparison, 2x2 salience-vs.-threshold
   control on NIC--USA, and exact per-topic participation frequencies sigma_t (Eq. 17)
   for NIC--USA and IRN--ISR (exported to results/unga_thematic_case_studies.json).

Outputs:
  - results/fable5_checks.json
  - results/farkas_certificates_34.json
  - results/unga_thematic_case_studies.json
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mcie import thresholds as T
from mcie.model import PairInstance, Region, SituationTable
from mcie.solvers import (
    SolveStatus,
    solve_fixed_band_mod_nr,
    solve_greedy_flip,
    solve_grid_dp,
    solve_pair_ilp,
    solve_safe_ilp,
    solve_unit_mod_nr,
)
from mcie.solvers.safe_budget import SafeBudgetModel
import run_baselines as RB


def _build_safe_reduction_table(
    n0: int,
    edges0: list[tuple[int, int]],
    k0: int,
    *,
    include_z: bool,
    lock_weights: bool = False,
) -> tuple[SituationTable, int]:
    p1 = max(0, math.ceil((3 - (n0 - k0)) / 2), 2 * k0 - n0)
    verts = list(range(n0))
    edges = list(edges0)
    nxt = n0
    for _ in range(p1):
        a, b, c = nxt, nxt + 1, nxt + 2
        verts.extend([a, b, c])
        edges.extend([(a, b), (b, c), (a, c)])
        nxt += 3
    n1 = n0 + 3 * p1
    k1 = k0 + p1
    q = n1 - k1
    assert q >= 3 and n1 - 2 * k1 >= 0
    p2 = n1 - 2 * k1
    for _ in range(p2):
        verts.append(nxt)
        nxt += 1
    N = len(verts)
    k = k1 + p2
    assert N == 2 * q and k == q
    m = 3 * q
    extra_z = 1 if include_z else 0
    extra_lock = (3 + 2 * (2 * q * q)) if lock_weights else 0
    n_agents = 3 + extra_z + len(edges) + extra_lock
    R = np.zeros((n_agents, m), dtype=np.int8)
    # a*: +1 on all 3q issues
    R[0, :] = 1
    # b*: -1 on 2q vertex issues, +1 on q padding issues
    R[1, : 2 * q] = -1
    R[1, 2 * q :] = 1
    # c0: -1 on all 3q issues
    R[2, :] = -1
    offset = 3
    if include_z:
        # z: 0 on 2q vertex issues, -1 on q padding issues
        R[offset, : 2 * q] = 0
        R[offset, 2 * q :] = -1
        offset += 1
    for e_idx, (u, v) in enumerate(edges):
        row = offset + e_idx
        R[row, : 2 * q] = 0
        R[row, u] = 1
        R[row, v] = 1
        R[row, 2 * q : 3 * q - 1] = -1
        R[row, 3 * q - 1] = 1
    offset += len(edges)
    if lock_weights:
        # b_+: 0 on V, +1 on P; b_-: 0 on V, -1 on P; b_1: +1 on V union P
        R[offset, : 2 * q] = 0
        R[offset, 2 * q :] = 1
        R[offset + 1, : 2 * q] = 0
        R[offset + 1, 2 * q :] = -1
        R[offset + 2, :] = 1
        offset += 3
        half_lo = (q - 1) // 2
        pad_indices = list(range(2 * q, 3 * q))
        for v_idx in range(2 * q):
            for p_idx in pad_indices:
                other_pads = [pp for pp in pad_indices if pp != p_idx]
                rp, rm = offset, offset + 1
                offset += 2
                R[rp, v_idx] = 1
                R[rm, v_idx] = -1
                for j_pos, pp in enumerate(other_pads):
                    if j_pos < half_lo:
                        R[rp, pp] = 1
                        R[rm, pp] = -1
                    else:
                        R[rp, pp] = -1
                        R[rm, pp] = 1
    assert offset == n_agents
    st = SituationTable(
        name="safe_fixed_13_23",
        ratings=R,
        observed=np.ones_like(R, dtype=bool),
        agent_ids=tuple(f"ag_{i}" for i in range(n_agents)),
        issue_ids=tuple(f"is_{j}" for j in range(m)),
    )
    return st, k


def verify_safe_fixed_threshold_reductions() -> dict:
    """Verify both Theorem 14 (budget k) and Corollary 15 (unbounded cost with z)."""
    rng = np.random.default_rng(20261126)
    checked_budget = 0
    checked_unbounded = 0
    for trial in range(30):
        n0 = int(rng.integers(4, 8))
        edges0 = [
            (u, v)
            for u in range(n0)
            for v in range(u + 1, n0)
            if rng.random() < 0.4
        ]
        adj0 = {u: set() for u in range(n0)}
        for u, v in edges0:
            adj0[u].add(v)
            adj0[v].add(u)
        alpha_g0 = max(
            size
            for size in range(n0 + 1)
            for S in combinations(range(n0), size)
            if all(v not in adj0[u] for i, u in enumerate(S) for v in S[i + 1 :])
        )
        for k0 in [alpha_g0, alpha_g0 + 1]:
            if k0 > n0:
                continue
            has_indep = k0 <= alpha_g0

            st_b, k = _build_safe_reduction_table(n0, edges0, k0, include_z=False)
            mdl_b = SafeBudgetModel(
                st_b, "ag_0", "ag_1", Fraction(1, 3), Fraction(2, 3), "AR", missing_policy="error"
            )
            res_b = mdl_b.solve("cost", h=0, cost_cap=k, time_limit=30)
            is_feas_b = res_b["status"] == "OPTIMAL" and res_b["cost"] <= k
            assert is_feas_b == has_indep, f"Budget mismatch trial={trial}: {is_feas_b} vs {has_indep}"
            checked_budget += 1

            st_u, q = _build_safe_reduction_table(n0, edges0, k0, include_z=True)
            mdl_u = SafeBudgetModel(
                st_u, "ag_0", "ag_1", Fraction(1, 3), Fraction(2, 3), "AR", missing_policy="error"
            )
            res_u = mdl_u.solve("cost", h=0, cost_cap=None, time_limit=30)
            is_feas_u = res_u["status"] == "OPTIMAL"
            assert is_feas_u == has_indep, f"Unbounded mismatch trial={trial}: {is_feas_u} vs {has_indep}"
            if is_feas_u:
                assert res_u["cost"] == q
            checked_unbounded += 1

    checked_locked_mixed = 0
    for edges_q3 in [
        [],
        [(u, v) for u in range(6) for v in range(u + 1, 6)],
        [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)],
        [(0, 1), (2, 3), (4, 5)],
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
        [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
    ]:
        adj3 = {u: set() for u in range(6)}
        for u, v in edges_q3:
            adj3[u].add(v)
            adj3[v].add(u)
        alpha3 = max(
            sz for sz in range(7) for S in combinations(range(6), sz)
            if all(v not in adj3[u] for i, u in enumerate(S) for v in S[i + 1 :])
        )
        has3 = alpha3 >= 3
        st_l, q_l = _build_safe_reduction_table(6, edges_q3, 3, include_z=True, lock_weights=True)
        res_l = solve_safe_ilp(
            st_l,
            agent_a="ag_0",
            agent_b="ag_1",
            target="AR",
            beta=Fraction(1, 3),
            alpha=Fraction(2, 3),
            operators=("mod", "del", "rew", "rew_half"),
            costs={"mod": 1, "del": 1, "rew": 1, "rew_half": 1},
        )
        assert (res_l.status == SolveStatus.OPTIMAL) == has3
        if has3:
            assert res_l.objective_value == Fraction(q_l)
            assert all(act.kind == "mod" for act in res_l.plan)
        checked_locked_mixed += 1

    return {
        "budget_k_instances_verified": checked_budget,
        "unbounded_z_instances_verified": checked_unbounded,
        "unbounded_locked_mixed_menu_verified": checked_locked_mixed,
        "all_matched": True,
    }


def build_hard_safe_inequalities(
    st: SituationTable,
    a: str,
    b: str,
    beta: Fraction,
    alpha: Fraction,
    target: str,
    missing_policy: str,
) -> tuple[int, list[tuple[dict[int, int], int]], int, int]:
    """Build deterministic A x <= b integer system for hard MCIE-Safe (y = 0)."""
    mdl = SafeBudgetModel(st, a, b, beta, alpha, target, missing_policy=missing_policy)
    nx = mdl.nx
    A_rows: list[tuple[dict[int, int], int]] = []
    max_abs_x = 0
    max_M = 0
    for row, lo, hi in zip(mdl.rows, mdl.lo, mdl.hi):
        for k, v in row.items():
            if k < nx:
                max_abs_x = max(max_abs_x, abs(int(v)))
            else:
                max_M = max(max_M, abs(int(v)))
        xp = {int(k): int(v) for k, v in sorted(row.items()) if k < nx}
        if np.isfinite(hi):
            A_rows.append((xp, int(round(hi))))
        if np.isfinite(lo):
            A_rows.append(({k: -v for k, v in xp.items()}, -int(round(lo))))
    # Also include 0 <= x_j <= 1 variable bounds explicitly so A^T u >= 0 is unconstrained in sign?
    # Note: in standard form x >= 0 and A x <= b (which already contains sum_{q!=keep} x_{t,q} <= 1),
    # Farkas lemma for {x >= 0 : A x <= b} = empty is: exists u >= 0 with A^T u >= 0 and b^T u < 0!
    return nx, A_rows, max_abs_x, max_M


def verify_saved_farkas_certificate(
    nx: int, A_rows: list[tuple[dict[int, int], int]], sparse_u: dict[str, str]
) -> tuple[bool, Fraction]:
    """Pure rational verification of u >= 0, A^T u >= 0, and b^T u < 0 (no LP solver)."""
    col_sums = [Fraction(0) for _ in range(nx)]
    b_dot = Fraction(0)
    for idx_str, val_str in sparse_u.items():
        i = int(idx_str)
        ui = Fraction(val_str)
        if ui < 0:
            return False, Fraction(0)
        if ui == 0:
            continue
        xp, bi = A_rows[i]
        b_dot += bi * ui
        for j, vij in xp.items():
            col_sums[j] += vij * ui
    ok = all(cs >= 0 for cs in col_sums) and (b_dot < 0)
    return ok, b_dot


def compute_and_verify_farkas(
    st: SituationTable,
    a: str,
    b: str,
    beta: Fraction,
    alpha: Fraction,
    target: str,
    missing_policy: str,
) -> tuple[dict, dict[str, str]]:
    nx, A_rows, max_abs_x, max_M = build_hard_safe_inequalities(
        st, a, b, beta, alpha, target, missing_policy
    )
    m_rows = len(A_rows)
    D = lil_matrix((nx, m_rows), dtype=np.float64)
    pb = np.zeros(m_rows, dtype=np.float64)
    for i, (xp, bi) in enumerate(A_rows):
        pb[i] = bi
        for j, vij in xp.items():
            D[j, i] = -vij
    dres = linprog(c=pb, A_ub=D.tocsc(), b_ub=-1e-6 * np.ones(nx), bounds=(0, 1), method="highs")
    assert dres.success and dres.fun < -1e-5
    sparse_u: dict[str, str] = {}
    for i, v in enumerate(dres.x):
        if v > 0:
            uf = Fraction(float(v))
            sparse_u[str(i)] = f"{uf.numerator}/{uf.denominator}"
    ok, b_dot = verify_saved_farkas_certificate(nx, A_rows, sparse_u)
    assert ok, f"Rational Farkas verification failed for {a}-{b} {target}"
    meta = {
        "exact_lp_farkas": ok,
        "nx": nx,
        "m_rows": m_rows,
        "max_abs_x": max_abs_x,
        "max_M": max_M,
        "dual_nnz": len(sparse_u),
        "b_dot_u": f"{b_dot.numerator}/{b_dot.denominator}",
    }
    return meta, sparse_u


def exact_ar_support_participation(pair: PairInstance, beta: Fraction) -> dict:
    """Exact minimum-support count M* and per-issue participation sigma_t (Eq. 17)."""
    m = len(pair.issue_ids)
    weights = [Fraction(int(w)) for w in pair.weights]
    d_cur = [Fraction(int(d2), 2) for d2 in pair.doubled_distances]
    # Under unit-cost full modification menu, max alliance gain on issue t is w_t * d_t
    gains = [weights[t] * d_cur[t] for t in range(m)]
    theta = sum(weights[t] * (d_cur[t] - beta) for t in range(m))
    assert theta > 0

    sorted_gains = sorted(gains, reverse=True)
    acc = Fraction(0)
    k_star = 0
    for g in sorted_gains:
        acc += g
        k_star += 1
        if acc >= theta:
            break
    assert acc >= theta

    # Group issues by distinct positive gain value (and 0-gain class)
    pos_classes = sorted({g for g in gains if g > 0}, reverse=True)
    class_counts = [sum(1 for g in gains if g == gv) for gv in pos_classes]
    r = len(pos_classes)

    # Enumerate valid tuples (i_1, ..., i_r) with sum i_j == k_star and sum i_j * g^{(j)} >= theta
    # Suffix max possible gain for pruning
    valid_tuples: list[tuple[tuple[int, ...], int]] = []

    def _enum_tuples(idx: int, rem_k: int, cur_gain: Fraction, prefix: list[int]) -> None:
        if idx == r:
            if rem_k == 0 and cur_gain >= theta:
                ways = 1
                for ij, nj in zip(prefix, class_counts):
                    ways *= math.comb(nj, ij)
                valid_tuples.append((tuple(prefix), ways))
            return
        max_rem_items = sum(class_counts[idx:])
        if rem_k > max_rem_items:
            return
        # Max gain achievable if taking rem_k largest remaining items
        rem_cap = rem_k
        max_extra = Fraction(0)
        for j2 in range(idx, r):
            take = min(rem_cap, class_counts[j2])
            max_extra += take * pos_classes[j2]
            rem_cap -= take
            if rem_cap == 0:
                break
        if cur_gain + max_extra < theta:
            return
        nj = class_counts[idx]
        lo_i = max(0, rem_k - sum(class_counts[idx + 1 :]))
        hi_i = min(nj, rem_k)
        for ij in range(lo_i, hi_i + 1):
            prefix.append(ij)
            _enum_tuples(idx + 1, rem_k - ij, cur_gain + ij * pos_classes[idx], prefix)
            prefix.pop()

    _enum_tuples(0, k_star, Fraction(0), [])
    M_star = sum(ways for _, ways in valid_tuples)
    assert M_star >= 1

    class_sigma: dict[Fraction, Fraction] = {Fraction(0): Fraction(0)}
    for j, (gv, nj) in enumerate(zip(pos_classes, class_counts)):
        num = sum(ways * tup[j] for tup, ways in valid_tuples)
        class_sigma[gv] = Fraction(num, M_star * nj)

    sigma_per_issue = [class_sigma[g] for g in gains]
    assert sum(sigma_per_issue, Fraction(0)) == Fraction(k_star)
    forced_count = sum(1 for s in sigma_per_issue if s == 1)
    return {
        "m": m,
        "total_weight": int(sum(pair.weights)),
        "d0": str(pair.exact_degree()),
        "d0_float": round(float(pair.exact_degree()), 4),
        "k_star": k_star,
        "M_star": M_star,
        "forced_count": forced_count,
        "unique_support": M_star == 1,
        "gain_classes": [
            {
                "doubled_gain": int(2 * gv),
                "gain": str(gv),
                "count": nj,
                "sigma": f"{class_sigma[gv].numerator}/{class_sigma[gv].denominator}",
                "sigma_float": round(float(class_sigma[gv]), 4),
            }
            for gv, nj in zip(pos_classes, class_counts)
        ]
        + (
            [
                {
                    "doubled_gain": 0,
                    "gain": "0",
                    "count": sum(1 for g in gains if g == 0),
                    "sigma": "0",
                    "sigma_float": 0.0,
                }
            ]
            if any(g == 0 for g in gains)
            else []
        ),
        "sigma_per_issue": sigma_per_issue,
        "gains": gains,
    }


def _quartiles(xs: list[float]) -> dict:
    arr = np.asarray(xs, dtype=float)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "median": round(float(med), 4),
        "q1": round(float(q1), 4),
        "q3": round(float(q3), 4),
        "iqr": round(float(q3 - q1), 4),
    }


def main() -> None:
    out: dict = {}
    print("[1/5] Verifying fixed-(1/3, 2/3) Theorem 14 & Corollary 15 reductions...")
    out["safe_fixed_13_23"] = verify_safe_fixed_threshold_reductions()
    print("   ->", out["safe_fixed_13_23"])

    unga_mask = SituationTable.load(ROOT / "data/processed/unga_2020_2025_v5_mask")
    unga_neut = SituationTable.load(ROOT / "data/processed/unga_2020_2025_v5_neutral")
    uci_mask = SituationTable.load(ROOT / "data/processed/uci_1984_mask")
    uci_neut = SituationTable.load(ROOT / "data/processed/uci_1984_neutral")

    print("[2/5] Exporting and verifying all 34 exact rational Farkas certificates...")
    safe_unga = json.loads((ROOT / "results/safe_matched_unga.json").read_text())
    safe_uci = json.loads((ROOT / "results/safe_matched_uci.json").read_text())
    b_un, a_un = Fraction(183, 1300), Fraction(118, 325)
    b_uc, a_uc = Fraction(11, 32), Fraction(13, 16)

    unga_pairs = [(p[1], p[2]) for p in safe_unga["unga"]["pairs"]]
    uci_pairs = [(p[1], p[2]) for p in safe_uci["uci"]["pairs"]]
    infeas_unga_nr_pairs = [("NIC", "USA"), ("IRN", "ISR"), ("JOR", "USA"), ("HTI", "ISR")]

    cert_archive: dict[str, dict] = {"unga_AR": {}, "unga_NR": {}, "uci_AR": {}, "uci_NR": {}}
    farkas_unga_ar, farkas_unga_nr, farkas_uci_ar, farkas_uci_nr = {}, {}, {}, {}

    for a, b in unga_pairs:
        meta, su = compute_and_verify_farkas(unga_neut, a, b, b_un, a_un, "AR", "neutral")
        farkas_unga_ar[f"{a}-{b}"] = meta
        cert_archive["unga_AR"][f"{a}-{b}"] = {**meta, "sparse_u": su}
    for a, b in infeas_unga_nr_pairs:
        meta, su = compute_and_verify_farkas(unga_neut, a, b, b_un, a_un, "NR", "neutral")
        farkas_unga_nr[f"{a}-{b}"] = meta
        cert_archive["unga_NR"][f"{a}-{b}"] = {**meta, "sparse_u": su}
    for a, b in uci_pairs:
        meta_ar, su_ar = compute_and_verify_farkas(uci_neut, a, b, b_uc, a_uc, "AR", "neutral")
        farkas_uci_ar[f"{a}-{b}"] = meta_ar
        cert_archive["uci_AR"][f"{a}-{b}"] = {**meta_ar, "sparse_u": su_ar}
        meta_nr, su_nr = compute_and_verify_farkas(uci_neut, a, b, b_uc, a_uc, "NR", "neutral")
        farkas_uci_nr[f"{a}-{b}"] = meta_nr
        cert_archive["uci_NR"][f"{a}-{b}"] = {**meta_nr, "sparse_u": su_nr}

    (ROOT / "results/farkas_certificates_34.json").write_text(
        json.dumps(cert_archive, indent=2) + "\n", encoding="utf-8"
    )
    out["farkas_certificates"] = {
        "unga_ar_certified": sum(v["exact_lp_farkas"] for v in farkas_unga_ar.values()),
        "unga_ar_total": len(farkas_unga_ar),
        "unga_nr_infeas_certified": sum(v["exact_lp_farkas"] for v in farkas_unga_nr.values()),
        "unga_nr_infeas_total": len(farkas_unga_nr),
        "uci_ar_certified": sum(v["exact_lp_farkas"] for v in farkas_uci_ar.values()),
        "uci_nr_certified": sum(v["exact_lp_farkas"] for v in farkas_uci_nr.values()),
        "unga_max_abs_x": max(v["max_abs_x"] for v in farkas_unga_ar.values()),
        "unga_max_M": max(v["max_M"] for v in list(farkas_unga_ar.values()) + list(farkas_unga_nr.values())),
        "uci_max_abs_x": max(v["max_abs_x"] for v in farkas_uci_ar.values()),
        "uci_max_M": max(v["max_M"] for v in list(farkas_uci_ar.values()) + list(farkas_uci_nr.values())),
        "archive_file": "results/farkas_certificates_34.json",
    }
    print("   ->", out["farkas_certificates"])

    print("[3/5] Official FixedBandNR vs ILP benchmark (plus heavy-issue & counterexample checks)...")
    # Counterexample check: w=(3,1), (+1,-1), (0,0), (1/5, 3/10) -> INFEASIBLE
    ce_pair = PairInstance(
        "a", "b", ("t0", "t1"),
        np.array([1, 0], dtype=np.int8),
        np.array([-1, 0], dtype=np.int8),
        np.array([3, 1], dtype=np.int64),
        np.arange(2),
    )
    assert solve_fixed_band_mod_nr(ce_pair, beta=Fraction(1, 5), alpha=Fraction(3, 10)).status == SolveStatus.INFEASIBLE
    assert solve_grid_dp(ce_pair, beta=Fraction(1, 5), alpha=Fraction(3, 10), operators=("mod",)).status == SolveStatus.INFEASIBLE
    assert solve_pair_ilp(ce_pair, target="NR", beta=Fraction(1, 5), alpha=Fraction(3, 10), operators=("mod",)).status == SolveStatus.INFEASIBLE

    fb_bench = []
    for m_syn in [100, 300, 1000]:
        rng = np.random.default_rng(700 + m_syn)
        ra = rng.choice([-1, 1], size=m_syn).astype(np.int8)
        rb = np.where(rng.random(m_syn) < 0.90, -ra, np.int8(0)).astype(np.int8)
        w = rng.integers(1, 1001, size=m_syn)
        pi = PairInstance("a", "b", tuple(f"t{i}" for i in range(m_syn)), ra, rb, w, np.arange(m_syn))
        assert pi.exact_degree() >= Fraction(3, 4)
        times_fb = []
        res_fb = None
        for _ in range(10):
            t0 = time.perf_counter()
            res_fb = solve_fixed_band_mod_nr(pi, beta=Fraction(1, 4), alpha=Fraction(3, 4))
            times_fb.append((time.perf_counter() - t0) * 1000)
        assert res_fb is not None and res_fb.status == SolveStatus.OPTIMAL and res_fb.validation["valid"]
        times_ilp = []
        res_ilp = None
        for _ in range(5):
            t0 = time.perf_counter()
            res_ilp = solve_pair_ilp(
                pi, beta=Fraction(1, 4), alpha=Fraction(3, 4), target="NR",
                operators=("mod",), max_scaled_weight=2_000_000,
            )
            times_ilp.append((time.perf_counter() - t0) * 1000)
        assert res_ilp is not None and res_ilp.status == SolveStatus.OPTIMAL
        assert res_fb.touched_issue_count == res_ilp.touched_issue_count
        fb_med = round(median(times_fb), 2)
        ilp_med = round(median(times_ilp), 2)
        fb_bench.append({
            "m": m_syn,
            "H": int(w.sum()),
            "n_heavy": int(res_fb.details["n_heavy"]),
            "opt": res_fb.touched_issue_count,
            "fb_ms_med": fb_med,
            "ilp_ms_med": ilp_med,
            "speedup": round(ilp_med / fb_med, 1),
        })
    out["fixed_band_nr_benchmark"] = fb_bench
    print("   -> light-only:", fb_bench)

    fb_heavy_sweep = []
    for h_cnt in [0, 3, 6, 9]:
        m_h = 40
        ra_h = np.ones(m_h, dtype=np.int8)
        rb_h = -np.ones(m_h, dtype=np.int8)
        w_h = np.asarray([100] * h_cnt + [1] * (m_h - h_cnt), dtype=np.int64)
        pi_h = PairInstance("a", "b", tuple(f"h{i}" for i in range(m_h)), ra_h, rb_h, w_h, np.arange(m_h))
        times_fb_h = []
        res_fb_h = None
        for _ in range(10):
            t0 = time.perf_counter()
            res_fb_h = solve_fixed_band_mod_nr(pi_h, beta=Fraction(1, 3), alpha=Fraction(5, 12))
            times_fb_h.append((time.perf_counter() - t0) * 1000)
        assert res_fb_h is not None and res_fb_h.status == SolveStatus.OPTIMAL
        assert int(res_fb_h.details["n_heavy"]) == h_cnt
        times_ilp_h = []
        res_ilp_h = None
        for _ in range(10):
            t0 = time.perf_counter()
            res_ilp_h = solve_pair_ilp(
                pi_h, beta=Fraction(1, 3), alpha=Fraction(5, 12), target="NR",
                operators=("mod",), max_scaled_weight=2_000_000,
            )
            times_ilp_h.append((time.perf_counter() - t0) * 1000)
        assert res_ilp_h is not None and res_ilp_h.status == SolveStatus.OPTIMAL
        assert res_fb_h.touched_issue_count == res_ilp_h.touched_issue_count
        fb_heavy_sweep.append({
            "m": m_h,
            "H": int(w_h.sum()),
            "n_heavy": int(res_fb_h.details["n_heavy"]),
            "heavy_states": int(res_fb_h.details.get("heavy_states", 0)),
            "opt": res_fb_h.touched_issue_count,
            "fb_ms_med": round(median(times_fb_h), 2),
            "ilp_ms_med": round(median(times_ilp_h), 2),
        })
    out["fixed_band_nr_heavy_sweep"] = fb_heavy_sweep
    print("   -> heavy sweep:", fb_heavy_sweep)

    print("[4/5] Global issue-conflict ranking baseline (Liu et al. 2026 adaptation)...")
    samples = json.loads((ROOT / "results/samples.json").read_text())
    glob_cmp = {}
    for ds_key, st, b_q, a_q in [
        ("unga", unga_mask, Fraction(13, 174), Fraction(381, 1106)),
        ("uci", uci_mask, Fraction(1, 3), Fraction(5, 6)),
    ]:
        c_hat = []
        for t in range(st.n_issues):
            obs_t = st.observed[:, t]
            vals = st.ratings[obs_t, t]
            n1 = int((vals == 1).sum())
            n0 = int((vals == 0).sum())
            nm1 = int((vals == -1).sum())
            tot = len(vals)
            pairs_t = tot * (tot - 1) // 2
            num2 = 2 * n1 * nm1 + n0 * (n1 + nm1)
            c_hat.append(Fraction(num2, 2 * pairs_t) if pairs_t > 0 else Fraction(0))
        ratios_ar = []
        exact_ar = 0
        for p in samples[ds_key]["heuristic_sample"]:
            pi = st.pair(p["a"], p["b"], missing_policy="exclude")
            k_opt = solve_greedy_flip(pi, beta=b_q, alpha=a_q, operators=("mod",)).touched_issue_count
            disp = [
                (c_hat[int(src_t)], idx, Fraction(int(d2), 2))
                for idx, (src_t, d2) in enumerate(zip(pi.source_issue_indices, pi.doubled_distances))
                if d2 > 0
            ]
            disp.sort(key=lambda x: (x[0], -x[1]), reverse=True)
            theta = sum(Fraction(int(d2), 2) - b_q for d2 in pi.doubled_distances)
            acc = Fraction(0)
            k_glob = 0
            for _, _, g in disp:
                acc += g
                k_glob += 1
                if acc >= theta:
                    break
            ratios_ar.append(k_glob / k_opt)
            exact_ar += int(k_glob == k_opt)
        glob_cmp[ds_key] = {
            "n_pairs": len(ratios_ar),
            "exact_ar": exact_ar,
            "mean_ratio": round(mean(ratios_ar), 4),
            "median_ratio": round(median(ratios_ar), 4),
            "max_ratio": round(max(ratios_ar), 4),
        }
    out["global_issue_conflict_baseline"] = glob_cmp
    print("   ->", glob_cmp)

    print("[5/5] Computing 2x2 salience control, 1,443-pair thematic paired comparison, and exact sigma_t...")
    # A. 2x2 salience-weight vs. threshold factorial on NIC--USA (624 shared resolutions, mask)
    b_eq, a_eq = Fraction(13, 174), Fraction(381, 1106)
    im = unga_mask.issue_metadata
    sal_w = (1 + im["total_no"].to_numpy(dtype=np.int64) + im["total_abstentions"].to_numpy(dtype=np.int64))
    unga_sal = SituationTable(
        name="unga_salience",
        ratings=unga_mask.ratings,
        observed=unga_mask.observed,
        agent_ids=unga_mask.agent_ids,
        issue_ids=unga_mask.issue_ids,
        weights=sal_w,
    )
    sal_q = T.quantile_thresholds(T.exact_pairwise_degrees(unga_sal, missing_policy="exclude"))
    b_sal, a_sal = sal_q.beta, sal_q.alpha
    p_nic_eq = unga_mask.pair("NIC", "USA", missing_policy="exclude")
    p_nic_sal = unga_sal.pair("NIC", "USA", missing_policy="exclude")
    out["unga_salience_2x2_nic_usa"] = {
        "eq_weights_eq_thresholds": {
            "ar": solve_greedy_flip(p_nic_eq, beta=b_eq, alpha=a_eq, operators=("mod",)).touched_issue_count,
            "nr": solve_unit_mod_nr(p_nic_eq, beta=b_eq, alpha=a_eq).touched_issue_count,
        },
        "eq_weights_sal_thresholds": {
            "ar": solve_greedy_flip(p_nic_eq, beta=b_sal, alpha=a_sal, operators=("mod",)).touched_issue_count,
            "nr": solve_unit_mod_nr(p_nic_eq, beta=b_sal, alpha=a_sal).touched_issue_count,
        },
        "sal_weights_eq_thresholds": {
            "ar": solve_greedy_flip(p_nic_sal, beta=b_eq, alpha=a_eq, operators=("mod",)).touched_issue_count,
            "nr": solve_fixed_band_mod_nr(p_nic_sal, beta=b_eq, alpha=a_eq).touched_issue_count,
        },
        "sal_weights_sal_thresholds": {
            "ar": solve_greedy_flip(p_nic_sal, beta=b_sal, alpha=a_sal, operators=("mod",)).touched_issue_count,
            "nr": solve_fixed_band_mod_nr(p_nic_sal, beta=b_sal, alpha=a_sal).touched_issue_count,
        },
    }
    print("   -> NIC-USA 2x2:", out["unga_salience_2x2_nic_usa"])

    # B. Thematic UNGA aggregation: stance formula stats + 1,443-pair paired comparison + exact sigma_t
    issues_df = unga_mask.issue_metadata.copy()
    groups = list(issues_df.groupby("agenda_title", sort=False))
    n_ag, n_topics = unga_mask.n_agents, len(groups)
    t_rat = np.zeros((n_ag, n_topics), dtype=np.int8)
    t_obs = np.zeros((n_ag, n_topics), dtype=bool)
    t_w = np.zeros(n_topics, dtype=np.int64)
    t_titles: list[str] = []
    abst_majority_nonzero = 0
    for t_idx, (title, gdf) in enumerate(groups):
        cols = gdf.index.to_numpy()
        obs_sub = unga_mask.observed[:, cols]
        rat_sub = unga_mask.ratings[:, cols]
        obs_cnt = obs_sub.sum(axis=1)
        t_obs[:, t_idx] = obs_cnt > 0
        sums = (rat_sub * obs_sub).sum(axis=1)
        stance = np.where(sums > 0, 1, np.where(sums < 0, -1, 0)).astype(np.int8)
        t_rat[:, t_idx] = stance
        n_abst = ((rat_sub == 0) & obs_sub).sum(axis=1)
        abst_majority_nonzero += int(((obs_cnt > 0) & (2 * n_abst > obs_cnt) & (stance != 0)).sum())
        t_w[t_idx] = len(cols)
        t_titles.append(str(title))

    unga_topic = SituationTable(
        name="unga_topic_weighted",
        ratings=t_rat,
        observed=t_obs,
        agent_ids=unga_mask.agent_ids,
        issue_ids=tuple(f"topic_{i:03d}" for i in range(n_topics)),
        weights=t_w,
    )
    top_degs = T.exact_pairwise_degrees(unga_topic, missing_policy="exclude")
    top_q = T.quantile_thresholds(top_degs)
    b_top, a_top = top_q.beta, top_q.alpha

    res_cr_set = {(a, b) for a, b, _ in RB.cr_pairs(unga_mask, a_eq, "exclude")}
    top_cr_set = {(a, b) for a, b, _ in RB.cr_pairs(unga_topic, a_top, "exclude")}
    common_cr = sorted(res_cr_set & top_cr_set)

    res_shares, top_shares, diff_shares, top_forced_shares = [], [], [], []
    top_unique = 0
    for a_id, b_id in common_cr:
        pr = unga_mask.pair(a_id, b_id, missing_policy="exclude")
        pt = unga_topic.pair(a_id, b_id, missing_policy="exclude")
        kr = solve_greedy_flip(pr, beta=b_eq, alpha=a_eq, operators=("mod",)).touched_issue_count
        kt = solve_greedy_flip(pt, beta=b_top, alpha=a_top, operators=("mod",)).touched_issue_count
        sr = kr / len(pr.issue_ids)
        st_sh = kt / len(pt.issue_ids)
        res_shares.append(sr)
        top_shares.append(st_sh)
        diff_shares.append(st_sh - sr)
        # Forced check via Proposition 16(ii) in O(m log m)
        gains_t = sorted(
            [Fraction(int(w)) * Fraction(int(d2), 2) for w, d2 in zip(pt.weights, pt.doubled_distances)],
            reverse=True,
        )
        theta_t = sum(
            Fraction(int(w)) * (Fraction(int(d2), 2) - b_top)
            for w, d2 in zip(pt.weights, pt.doubled_distances)
        )
        s_kt = sum(gains_t[:kt], Fraction(0))
        g_next = gains_t[kt] if kt < len(gains_t) else Fraction(0)
        n_forced = sum(1 for j in range(kt) if s_kt - gains_t[j] + g_next < theta_t)
        top_forced_shares.append(n_forced / kt)
        top_unique += int(n_forced == kt)

    # Co-voted resolution sensitivity across the 1,443 common CR pairs
    topic_cols = [gdf.index.to_numpy() for _, gdf in groups]
    shared_cells_total = 0
    zero_covoted_cells = 0
    pairs_zero_covoted = 0
    stance_changed_cells = 0
    pairs_stance_changed = 0
    covoted_cr_count = 0
    covoted_ar_shares: list[float] = []
    for a_id, b_id in common_cr:
        ia = unga_mask.agent_index(a_id)
        ib = unga_mask.agent_index(b_id)
        shared_t = np.flatnonzero(t_obs[ia] & t_obs[ib])
        shared_cells_total += int(len(shared_t))
        has_zero = False
        has_chg = False
        ca_list, cb_list, cw_list, ct_ids = [], [], [], []
        for t_idx in shared_t:
            cols = topic_cols[int(t_idx)]
            co = unga_mask.observed[ia, cols] & unga_mask.observed[ib, cols]
            if not co.any():
                zero_covoted_cells += 1
                has_zero = True
                continue
            sa_sum = int(unga_mask.ratings[ia, cols[co]].sum())
            sb_sum = int(unga_mask.ratings[ib, cols[co]].sum())
            sa_co = 1 if sa_sum > 0 else (-1 if sa_sum < 0 else 0)
            sb_co = 1 if sb_sum > 0 else (-1 if sb_sum < 0 else 0)
            if sa_co != int(t_rat[ia, t_idx]) or sb_co != int(t_rat[ib, t_idx]):
                stance_changed_cells += 1
                has_chg = True
            ca_list.append(sa_co)
            cb_list.append(sb_co)
            cw_list.append(int(t_w[t_idx]))
            ct_ids.append(f"topic_{int(t_idx):03d}")
        pairs_zero_covoted += int(has_zero)
        pairs_stance_changed += int(has_chg)
        if ca_list:
            p_co = PairInstance(
                a_id,
                b_id,
                tuple(ct_ids),
                np.asarray(ca_list, dtype=np.int8),
                np.asarray(cb_list, dtype=np.int8),
                np.asarray(cw_list, dtype=np.int64),
                np.arange(len(ca_list)),
            )
            if p_co.exact_degree() >= a_top:
                covoted_cr_count += 1
                k_co = solve_greedy_flip(p_co, beta=b_top, alpha=a_top, operators=("mod",)).touched_issue_count
                covoted_ar_shares.append(k_co / len(ca_list))

    # Also compute exact case-study topic tables for NIC--USA and IRN--ISR
    case_studies: dict[str, dict] = {}
    for a_id, b_id in (("NIC", "USA"), ("IRN", "ISR")):
        pt = unga_topic.pair(a_id, b_id, missing_policy="exclude")
        sp = exact_ar_support_participation(pt, b_top)
        nr_res = solve_fixed_band_mod_nr(pt, beta=b_top, alpha=a_top)
        topic_rows = []
        for local_idx, src_idx in enumerate(pt.source_issue_indices):
            sig = sp["sigma_per_issue"][local_idx]
            g = sp["gains"][local_idx]
            topic_rows.append({
                "topic_id": pt.issue_ids[local_idx],
                "agenda_title": t_titles[int(src_idx)],
                "weight": int(pt.weights[local_idx]),
                f"stance_{a_id}": int(pt.attitudes_a[local_idx]),
                f"stance_{b_id}": int(pt.attitudes_b[local_idx]),
                "doubled_distance": int(pt.doubled_distances[local_idx]),
                "doubled_gain": int(2 * g),
                "forced": bool(sig == 1),
                "sigma": f"{sig.numerator}/{sig.denominator}" if sig.denominator != 1 else str(sig.numerator),
                "sigma_float": round(float(sig), 6),
            })
        topic_rows.sort(key=lambda r: (-r["sigma_float"], -r["doubled_gain"], r["topic_id"]))
        case_studies[f"{a_id}--{b_id}"] = {
            "m_shared_topics": sp["m"],
            "total_weight": sp["total_weight"],
            "d0": sp["d0"],
            "d0_float": sp["d0_float"],
            "k_ar": sp["k_star"],
            "k_nr": nr_res.touched_issue_count,
            "M_star": sp["M_star"],
            "forced_count": sp["forced_count"],
            "unique_support": sp["unique_support"],
            "gain_classes": sp["gain_classes"],
            "topics": topic_rows,
        }

    (ROOT / "results/unga_thematic_case_studies.json").write_text(
        json.dumps(case_studies, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    out["unga_thematic"] = {
        "n_topics": n_topics,
        "total_weight": int(t_w.sum()),
        "observed_state_topic_cells": int(t_obs.sum()),
        "abstention_majority_nonzero_stance_cells": abst_majority_nonzero,
        "beta": str(b_top),
        "alpha": str(a_top),
        "n_res_cr": len(res_cr_set),
        "n_topic_cr": len(top_cr_set),
        "n_common_cr": len(common_cr),
        "paired_common_cr": {
            "resolution_ar_share": _quartiles(res_shares),
            "topic_ar_share": _quartiles(top_shares),
            "paired_diff_topic_minus_res": _quartiles(diff_shares),
            "topic_forced_share": _quartiles(top_forced_shares),
            "topic_unique_supports": top_unique,
        },
        "covoted_sensitivity": {
            "shared_state_pair_topic_cells": shared_cells_total,
            "zero_covoted_cells": zero_covoted_cells,
            "pairs_with_zero_covoted_cell": pairs_zero_covoted,
            "stance_changed_cells": stance_changed_cells,
            "pairs_with_stance_change": pairs_stance_changed,
            "pairs_remaining_in_cr": covoted_cr_count,
            "covoted_topic_ar_share": _quartiles(covoted_ar_shares),
        },
        "case_studies_summary": {
            k: {kk: vv for kk, vv in v.items() if kk != "topics"}
            for k, v in case_studies.items()
        },
        "case_studies_file": "results/unga_thematic_case_studies.json",
    }
    print("   -> Thematic summary:", json.dumps(out["unga_thematic"]["paired_common_cr"]))
    print("   -> NIC--USA classes:", case_studies["NIC--USA"]["gain_classes"])
    print("   -> IRN--ISR M*:", case_studies["IRN--ISR"]["M_star"], "k_ar:", case_studies["IRN--ISR"]["k_ar"])

    (ROOT / "results/fable5_checks.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Saved results/fable5_checks.json")


if __name__ == "__main__":
    main()
