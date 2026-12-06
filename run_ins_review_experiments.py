"""Experiments addressing external peer-review items (审稿意见_INS_MCIE.md):
1. Pawlak (1998) Middle East conflict table comparison vs. reducts & group resolution.
2. UCI m_min >= 5 primary mask protocol (eliminating m = 1 overlap artifacts).
3. Post-intervention quantile threshold endogeneity check & DTRS (1/3, 2/3) Safe/plan study.
4. Semantic UNGA 174-topic study: touched weight shares, |Delta r| & w_g|Delta r| costs,
   upward reweighting (rew_double), and core-interest keep-only actionability locks.
5. Non-worsening directional MCIE-Safe+ (penalizing only AR->NR/CR and NR->CR) + Rand20 spread.
6. Exact 16-bit submask SOS solver proving global optima for all 20 UCI MCIE-Safe instances.
"""

from __future__ import annotations

import ctypes
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mcie import thresholds as T
from mcie.model import PairInstance, Region, SituationTable, classify_degree
from mcie.solvers import (
    SolveStatus,
    solve_cost_dp,
    solve_cost_fptas,
    solve_fixed_band_mod_nr,
    solve_greedy_flip,
    solve_grid_dp,
    solve_pair_ilp,
    solve_safe_ilp,
    solve_unit_mod_nr,
)
from mcie.solvers.safe_budget import SafeBudgetModel
import run_baselines as RB
import run_fable5_checks as RFC


def quartiles(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    arr = np.asarray(xs, dtype=float)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "n": len(xs),
        "min": round(float(arr.min()), 4),
        "q1": round(float(q1), 4),
        "median": round(float(med), 4),
        "q3": round(float(q3), 4),
        "max": round(float(arr.max()), 4),
        "iqr": round(float(q3 - q1), 4),
        "mean": round(float(arr.mean()), 4),
    }

def run_pawlak_middle_east() -> dict:
    """Compare preservation reducts, group resolution, MCIE, and MCIE-Safe on Pawlak (1998)."""
    agents = ("Israel", "Egypt", "Palestinians", "Jordan", "Syria", "Saudi Arabia")
    issues = (
        "t1_palestinian_state",
        "t2_jordan_river_outpost",
        "t3_east_jerusalem",
        "t4_golan_heights",
        "t5_palestinian_citizenship",
    )
    R = np.asarray(
        [
            [-1, +1, +1, +1, +1],  # Israel
            [+1,  0, -1, -1, -1],  # Egypt
            [+1, -1, -1, -1,  0],  # Palestinians
            [ 0, -1, -1,  0, +1],  # Jordan
            [+1, -1, -1, +1, -1],  # Syria
            [+1, -1, -1, +1, +1],  # Saudi Arabia
        ],
        dtype=np.int8,
    )
    st = SituationTable("pawlak_1998", R, np.ones_like(R, dtype=bool), agents, issues)
    beta, alpha = Fraction(1, 3), Fraction(2, 3)

    # 1. Full 15-pair partition (identical under (1/3, 2/3) and (0.35, 0.65))
    base_regs = {}
    for i, j in combinations(range(len(agents)), 2):
        deg = st.pair(i, j).exact_degree()
        base_regs[(agents[i], agents[j])] = (str(deg), classify_degree(deg, beta, alpha).value)

    # 2. Preservation reducts (Lang 2022; Zhang & Chen 2025): minimal subsets K preserving all 15 regions
    reducts = []
    for sz in range(1, 6):
        for cols in combinations(range(5), sz):
            ok = True
            for i, j in combinations(range(6), 2):
                d_sub = Fraction(int(np.abs(R[i, list(cols)] - R[j, list(cols)]).sum()), 2 * sz)
                if classify_degree(d_sub, beta, alpha).value != base_regs[(agents[i], agents[j])][1]:
                    ok = False
                    break
            if ok and not any(set(prev).issubset(cols) for prev in reducts):
                reducts.append(cols)

    # 3. Issue-wise conflict degree C_hat(t) (Liu et al. 2026)
    issue_conflicts = {}
    for t in range(5):
        vals = R[:, t]
        c_sum = sum(abs(int(vals[i]) - int(vals[j])) for i, j in combinations(range(6), 2))
        issue_conflicts[issues[t]] = round(c_sum / (2 * 15), 4)

    # 4. Compare target pairs Israel--Palestinians and Israel--Egypt
    pair_out = {}
    for b_name in ("Palestinians", "Egypt"):
        p = st.pair("Israel", b_name)
        ar_unit = solve_greedy_flip(p, beta=beta, alpha=alpha, operators=("mod",))
        nr_unit = solve_unit_mod_nr(p, beta=beta, alpha=alpha)
        ar_mag = solve_cost_dp(p, beta=beta, alpha=alpha, operators=("mod",), mod_cost_mode="magnitude")
        nr_mag = solve_unit_mod_nr(p, beta=beta, alpha=alpha, mod_cost_mode="magnitude")
        # Core-interest lock: lock t1 (Palestinian state) and t3 (East Jerusalem) to keep-only!
        ar_lock_mod = solve_cost_dp(p, beta=beta, alpha=alpha, operators=("mod",), locked_issues=(0, 2))
        ar_lock_rew = solve_cost_dp(
            p, beta=beta, alpha=alpha, operators=("mod", "del", "rew_double"), locked_issues=(0, 2)
        )
        # Safe and Non-worsening Safe+
        mdl_s_ar = SafeBudgetModel(st, "Israel", b_name, beta, alpha, "AR")
        mdl_s_nr = SafeBudgetModel(st, "Israel", b_name, beta, alpha, "NR")
        mdl_nw_ar = SafeBudgetModel(st, "Israel", b_name, beta, alpha, "AR", non_worsening=True)
        mdl_nw_nr = SafeBudgetModel(st, "Israel", b_name, beta, alpha, "NR", non_worsening=True)
        pair_out[f"Israel--{b_name}"] = {
            "d0": str(p.exact_degree()),
            "ar_unit_k": ar_unit.touched_issue_count,
            "nr_unit_k": nr_unit.touched_issue_count,
            "ar_mag_cost": int(ar_mag.objective_value),
            "nr_mag_cost": int(nr_mag.objective_value),
            "locked_t1_t3_mod_only_status": ar_lock_mod.status.value,
            "locked_t1_t3_mod_only_cost": int(ar_lock_mod.objective_value) if ar_lock_mod.objective_value is not None else None,
            "locked_t1_t3_with_del_rew_status": ar_lock_rew.status.value,
            "locked_t1_t3_with_del_rew_plan": [(a.issue_id, a.action_id) for a in ar_lock_rew.plan],
            "hard_safe_ar": mdl_s_ar.solve("cost", h=0),
            "hard_safe_nr": mdl_s_nr.solve("cost", h=0),
            "min_chg_ar": mdl_s_ar.solve("changes"),
            "non_worsening_hard_ar": mdl_nw_ar.solve("cost", h=0),
            "non_worsening_hard_nr": mdl_nw_nr.solve("cost", h=0),
        }
    return {
        "partition_counts": {
            reg: sum(1 for _, r in base_regs.values() if r == reg) for reg in ("AR", "NR", "CR")
        },
        "pairs": {f"{a}--{b}": v for (a, b), v in base_regs.items()},
        "full_table_reducts": [[issues[i] for i in r] for r in reducts],
        "issue_conflict_scores": issue_conflicts,
        "target_comparisons": pair_out,
    }


def _fast_exact_pairwise(st: SituationTable, m_min: int = 1):
    """Vectorized exact (num, den, m_shared) upper-triangle arrays for exclude/error."""
    obs = np.asarray(st.observed, dtype=np.int64)
    rat = np.asarray(st.ratings, dtype=np.int64)
    w = np.asarray(st.weights if st.weights is not None else np.ones(st.n_issues), dtype=np.int64)
    n = st.n_agents
    m_sh = obs @ obs.T
    w_obs = obs * w[None, :]
    w_sh = w_obs @ obs.T
    # |r_i - r_j| on observed pairs via indicator decomposition over {-1, 0, +1}
    p1 = (rat == 1) * obs
    p0 = (rat == 0) * obs
    pm1 = (rat == -1) * obs
    wp1, wp0, wpm1 = p1 * w[None, :], p0 * w[None, :], pm1 * w[None, :]
    s_num = (
        2 * (wp1 @ pm1.T + wpm1 @ p1.T)
        + (wp1 @ p0.T + wp0 @ p1.T + wpm1 @ p0.T + wp0 @ pm1.T)
    )
    iu, ju = np.triu_indices(n, k=1)
    keep = (m_sh[iu, ju] >= m_min) & (w_sh[iu, ju] > 0)
    return iu[keep], ju[keep], s_num[iu, ju][keep], (2 * w_sh[iu, ju])[keep], m_sh[iu, ju][keep]


def _exact_quantiles_from_nd(num: np.ndarray, den: np.ndarray) -> tuple[Fraction, Fraction, dict]:
    vals_f = num / den
    order = np.argsort(vals_f, kind="mergesort")
    L = len(order)
    def pick(p: int, q: int) -> Fraction:
        idx = max(0, min(L - 1, -(- (p * L) // q) - 1))
        k = int(order[idx])
        return Fraction(int(num[k]), int(den[k]))
    beta = pick(1, 3)
    alpha = pick(9, 10)
    # exact integer comparison: num/den <= beta_n/beta_d <=> num * beta_d <= beta_n * den
    ar = int((num * beta.denominator <= beta.numerator * den).sum())
    cr = int((num * alpha.denominator >= alpha.numerator * den).sum())
    nr = L - ar - cr
    return beta, alpha, {"AR": ar, "NR": nr, "CR": cr, "total": L}


def run_uci_mmin5() -> dict:
    """Major 6: UCI mask with m_min >= 5 (eliminating m = 1 overlap artifacts)."""
    uci = SituationTable.load(ROOT / "data/processed/uci_1984_mask")
    iu1, ju1, n1, d1, m1 = _fast_exact_pairwise(uci, m_min=1)
    b1, a1, cnt1 = _exact_quantiles_from_nd(n1, d1)
    iu5, ju5, n5, d5, m5 = _fast_exact_pairwise(uci, m_min=5)
    b5, a5, cnt5 = _exact_quantiles_from_nd(n5, d5)
    bd, ad = Fraction(1, 3), Fraction(2, 3)
    ar_d = int((n5 * bd.denominator <= bd.numerator * d5).sum())
    cr_d = int((n5 * ad.denominator >= ad.numerator * d5).sum())
    cnt5_dtrs = {"AR": ar_d, "NR": len(n5) - ar_d - cr_d, "CR": cr_d, "total": len(n5)}

    out_regimes = {}
    for label, beta, alpha in [("quantile_m5", b5, a5), ("dtrs_13_23_m5", bd, ad)]:
        cr_mask = (n5 * alpha.denominator >= alpha.numerator * d5)
        cr_list = [
            (uci.agent_ids[int(iu5[k])], uci.agent_ids[int(ju5[k])], Fraction(int(n5[k]), int(d5[k])))
            for k in np.flatnonzero(cr_mask)
        ]
        ar_ks, nr_ks, ar_sh, bin_nr_ok = [], [], [], 0
        for a_id, b_id, _ in cr_list:
            p = uci.pair(a_id, b_id, missing_policy="exclude")
            ra = solve_greedy_flip(p, beta=beta, alpha=alpha, operators=("mod",))
            rn = solve_unit_mod_nr(p, beta=beta, alpha=alpha)
            ar_ks.append(ra.touched_issue_count)
            nr_ks.append(rn.touched_issue_count)
            ar_sh.append(ra.touched_issue_count / len(p.issue_ids))
            # Check binary-only {-1, +1} NR feasibility (step size 1 on unweighted issues)
            u_hi = (2 * len(p.issue_ids) * alpha.numerator - 1) // alpha.denominator
            u_lo = (2 * len(p.issue_ids) * beta.numerator) // beta.denominator + 1
            bin_nr_ok += int(any((u % 2 == int(p.doubled_distances.sum()) % 2) for u in range(u_lo, u_hi + 1)))
        out_regimes[label] = {
            "beta": str(beta),
            "alpha": str(alpha),
            "n_cr": len(cr_list),
            "ar_k": quartiles(ar_ks),
            "nr_k": quartiles(nr_ks),
            "ar_touch_share": quartiles(ar_sh),
            "binary_only_nr_feasible": bin_nr_ok,
            "binary_only_nr_feasible_pct": round(100.0 * bin_nr_ok / max(1, len(cr_list)), 2),
        }
    return {
        "m1_summary": {"beta": str(b1), "alpha": str(a1), "counts": cnt1},
        "m5_quantile_summary": {"beta": str(b5), "alpha": str(a5), "counts": cnt5},
        "m5_dtrs_summary": {"beta": "1/3", "alpha": "2/3", "counts": cnt5_dtrs},
        "dropped_pairs_m_lt_5": int(len(n1) - len(n5)),
        "retained_pct": round(100.0 * len(n5) / len(n1), 2),
        "all_cr_exact_stats": out_regimes,
    }


def dtrs_thresholds_from_losses(losses: tuple[int, int, int, int, int, int]) -> tuple[Fraction, Fraction]:
    """Compute exact (beta, alpha) from (lam_CC, lam_NC, lam_AC, lam_CA, lam_NA, lam_AA)."""
    l_cc, l_nc, l_ac, l_ca, l_na, l_aa = losses
    beta = Fraction(l_na - l_aa, (l_na - l_aa) + (l_ac - l_nc))
    alpha = Fraction(l_ca - l_na, (l_ca - l_na) + (l_nc - l_cc))
    return beta, alpha


def run_endogeneity_and_dtrs() -> dict:
    """Major 2 & Clarification 1: Quantile endogeneity check + full DTRS (1/3, 2/3) & (1/4, 1/2) stats."""
    unga = SituationTable.load(ROOT / "data/processed/unga_2020_2025_v5_mask")
    uci = SituationTable.load(ROOT / "data/processed/uci_1984_mask")

    endo = {}
    for ds_name, st, m_min in [("unga_mask", unga, 1), ("uci_mask_m5", uci, 5)]:
        iu, ju, num0, den0, _ = _fast_exact_pairwise(st, m_min=m_min)
        b0, a0, cnt0 = _exact_quantiles_from_nd(num0, den0)
        cr_list = [
            (st.agent_ids[int(iu[k])], st.agent_ids[int(ju[k])], Fraction(int(num0[k]), int(den0[k])))
            for k in np.flatnonzero(num0 * a0.denominator >= a0.numerator * den0)
        ]
        sampled = RB.sample_pairs(cr_list, n_strata=20, n_random=20, seed=17)
        mod_db, mod_da, mod_preserved = [], [], 0
        del_db, del_da, del_preserved, del_feas, del_collapsed_mmin = [], [], 0, 0, 0
        del_tight002_feas, del_tight002_preserved, fra_pak_witness = 0, 0, None
        for a_id, b_id, _, _ in sampled:
            p = st.pair(a_id, b_id, missing_policy="exclude")
            res_m = solve_greedy_flip(p, beta=b0, alpha=a0, operators=("mod",))
            R2 = st.ratings.copy()
            ia, ib = st.agent_index(a_id), st.agent_index(b_id)
            for act in res_m.plan:
                col = int(p.source_issue_indices[act.issue_index])
                row = ia if act.metadata.get("changed_side") == "a" else ib
                R2[row, col] = int(act.metadata["new_rating"])
            st_m = SituationTable("m", R2, st.observed, st.agent_ids, st.issue_ids, st.weights)
            _, _, nm, dm, _ = _fast_exact_pairwise(st_m, m_min=m_min)
            bm, am, _ = _exact_quantiles_from_nd(nm, dm)
            mod_db.append(float(abs(bm - b0)))
            mod_da.append(float(abs(am - a0)))
            mod_preserved += int(res_m.post_degree <= bm)

            res_d = solve_greedy_flip(p, beta=b0, alpha=a0, operators=("del",))
            if res_d.status == SolveStatus.OPTIMAL:
                del_feas += 1
                obs2 = st.observed.copy()
                for act in res_d.plan:
                    obs2[:, int(p.source_issue_indices[act.issue_index])] = False
                st_d = SituationTable("d", st.ratings, obs2, st.agent_ids, st.issue_ids, st.weights)
                _, _, nd, dd, _ = _fast_exact_pairwise(st_d, m_min=m_min)
                if len(nd) == 0:
                    del_collapsed_mmin += 1
                    _, _, nd, dd, _ = _fast_exact_pairwise(st_d, m_min=1)
                if len(nd) > 0:
                    bd_new, ad_new, _ = _exact_quantiles_from_nd(nd, dd)
                    del_db.append(float(abs(bd_new - b0)))
                    del_da.append(float(abs(ad_new - a0)))
                    del_preserved += int(res_d.post_degree <= bd_new)
            if ds_name == "unga_mask":
                rt_d = solve_greedy_flip(p, beta=b0 - Fraction(1, 50), alpha=a0, operators=("del",))
                if rt_d.status == SolveStatus.OPTIMAL:
                    del_tight002_feas += 1
                    obs_t = st.observed.copy()
                    for act in rt_d.plan:
                        obs_t[:, int(p.source_issue_indices[act.issue_index])] = False
                    st_dt = SituationTable("dt", st.ratings, obs_t, st.agent_ids, st.issue_ids, st.weights)
                    _, _, ndt, ddt, _ = _fast_exact_pairwise(st_dt, m_min=1)
                    bdt_new, _, _ = _exact_quantiles_from_nd(ndt, ddt)
                    del_tight002_preserved += int(rt_d.post_degree <= bdt_new)
                    if (a_id, b_id) == ("FRA", "PAK"):
                        fra_pak_witness = {"post_degree": str(rt_d.post_degree), "recomputed_beta": str(bdt_new)}
        endo[ds_name] = {
            "n_sampled": len(sampled),
            "beta0": str(b0), "alpha0": str(a0),
            "mod_abs_delta_beta": quartiles(mod_db),
            "mod_abs_delta_alpha": quartiles(mod_da),
            "mod_still_ar_under_post_quantile": mod_preserved,
            "del_feasible": del_feas,
            "del_collapsed_below_mmin": del_collapsed_mmin,
            "del_abs_delta_beta": quartiles(del_db),
            "del_abs_delta_alpha": quartiles(del_da),
            "del_still_ar_under_post_quantile": del_preserved,
            "del_tight002_feasible": del_tight002_feas if ds_name == "unga_mask" else None,
            "del_tight002_still_ar_under_post_quantile": del_tight002_preserved if ds_name == "unga_mask" else None,
            "fra_pak_tight002_witness": fra_pak_witness,
        }

    unga_dtrs = {}
    iu_u, ju_u, nu, du, _ = _fast_exact_pairwise(unga, m_min=1)
    for label, losses in [("dtrs_13_23", (0, 2, 6, 6, 2, 0)), ("dtrs_14_12", (0, 3, 6, 4, 1, 0))]:
        beta, alpha = dtrs_thresholds_from_losses(losses)
        ar_c = int((nu * beta.denominator <= beta.numerator * du).sum())
        cr_mask = (nu * alpha.denominator >= alpha.numerator * du)
        cr_c = int(cr_mask.sum())
        ar_ks, nr_ks, ar_sh = [], [], []
        for k in np.flatnonzero(cr_mask):
            p = unga.pair(unga.agent_ids[int(iu_u[k])], unga.agent_ids[int(ju_u[k])], missing_policy="exclude")
            ra = solve_greedy_flip(p, beta=beta, alpha=alpha, operators=("mod",))
            rn = solve_unit_mod_nr(p, beta=beta, alpha=alpha)
            ar_ks.append(ra.touched_issue_count)
            nr_ks.append(rn.touched_issue_count)
            ar_sh.append(ra.touched_issue_count / len(p.issue_ids))
        unga_dtrs[label] = {
            "losses": list(losses), "beta": str(beta), "alpha": str(alpha),
            "counts": {"AR": ar_c, "NR": len(nu) - ar_c - cr_c, "CR": cr_c, "total": len(nu)},
            "ar_k": quartiles(ar_ks), "nr_k": quartiles(nr_ks), "ar_touch_share": quartiles(ar_sh),
        }
    return {"quantile_endogeneity": endo, "unga_dtrs_regimes": unga_dtrs}


def _build_unga_topic_table(unga_mask: SituationTable):
    issues_df = unga_mask.issue_metadata.copy()
    groups = list(issues_df.groupby("agenda_title", sort=False))
    n_ag, n_topics = unga_mask.n_agents, len(groups)
    t_rat = np.zeros((n_ag, n_topics), dtype=np.int8)
    t_obs = np.zeros((n_ag, n_topics), dtype=bool)
    t_w = np.zeros(n_topics, dtype=np.int64)
    t_unanim = np.zeros((n_ag, n_topics), dtype=bool)
    t_titles: list[str] = []
    for t_idx, (title, gdf) in enumerate(groups):
        cols = gdf.index.to_numpy()
        obs_sub = unga_mask.observed[:, cols]
        rat_sub = unga_mask.ratings[:, cols]
        obs_cnt = obs_sub.sum(axis=1)
        t_obs[:, t_idx] = obs_cnt > 0
        sums = (rat_sub * obs_sub).sum(axis=1)
        stance = np.where(sums > 0, 1, np.where(sums < 0, -1, 0)).astype(np.int8)
        t_rat[:, t_idx] = stance
        # Unanimous non-abstaining bloc commitment across >= 8 resolutions
        t_unanim[:, t_idx] = (obs_cnt >= 8) & (np.abs(sums) == obs_cnt)
        t_w[t_idx] = len(cols)
        t_titles.append(str(title))
    st_top = SituationTable(
        name="unga_topic_weighted",
        ratings=t_rat,
        observed=t_obs,
        agent_ids=unga_mask.agent_ids,
        issue_ids=tuple(f"topic_{i:03d}" for i in range(n_topics)),
        weights=t_w,
    )
    return st_top, t_titles, t_unanim


def _plan_weight_share(pair: PairInstance, res) -> float:
    tot_w = int(np.asarray(pair.weights, dtype=np.int64).sum())
    touched_w = sum(int(pair.weights[a.issue_index]) for a in res.plan)
    return touched_w / max(1, tot_w)


def run_semantic_unga_topics() -> dict:
    """Major 1, Major 3, Minor 11: UNGA 174-topic weight shares, |Delta r| menus, & core locks."""
    unga_mask = SituationTable.load(ROOT / "data/processed/unga_2020_2025_v5_mask")
    st_top, t_titles, t_unanim = _build_unga_topic_table(unga_mask)
    _, _, nr0, dr0, _ = _fast_exact_pairwise(unga_mask, m_min=1)
    b_res, a_res, _ = _exact_quantiles_from_nd(nr0, dr0)
    iu_t, ju_t, nt0, dt0, _ = _fast_exact_pairwise(st_top, m_min=1)
    b_top, a_top, cnt_top_q = _exact_quantiles_from_nd(nt0, dt0)

    # 1. Minor 11: 1,443 common quantile CR pairs — topic share vs. weight share
    res_cr = {(a, b) for a, b, _ in RB.cr_pairs(unga_mask, a_res, "exclude")}
    top_cr = {(a, b) for a, b, _ in RB.cr_pairs(st_top, a_top, "exclude")}
    common_cr = sorted(res_cr & top_cr)
    res_sh, top_cnt_sh, top_wt_sh = [], [], []
    for a_id, b_id in common_cr:
        pr = unga_mask.pair(a_id, b_id, missing_policy="exclude")
        pt = st_top.pair(a_id, b_id, missing_policy="exclude")
        rr = solve_greedy_flip(pr, beta=b_res, alpha=a_res, operators=("mod",))
        rt = solve_greedy_flip(pt, beta=b_top, alpha=a_top, operators=("mod",))
        res_sh.append(rr.touched_issue_count / len(pr.issue_ids))
        top_cnt_sh.append(rt.touched_issue_count / len(pt.issue_ids))
        top_wt_sh.append(_plan_weight_share(pt, rt))

    def _solve_ar_mag(pt, beta, alpha, ops, locked=()):
        r = solve_cost_dp(
            pt, beta=beta, alpha=alpha, operators=ops,
            mod_cost_mode="magnitude", locked_issues=locked, max_states=20_000,
        )
        if r.status == SolveStatus.RESOURCE_LIMIT:
            r = solve_pair_ilp(pt, target="AR", beta=beta, alpha=alpha, operators=ops, mod_cost_mode="magnitude", locked_issues=locked)
        return r

    # 2. Major 1 & 3 across both quantile and DTRS (1/3, 2/3) CR pairs on 174 topics
    regime_studies = {}
    for label, beta, alpha in [("quantile", b_top, a_top), ("dtrs_13_23", Fraction(1, 3), Fraction(2, 3))]:
        cr_pairs_reg = RB.cr_pairs(st_top, alpha, "exclude")
        mag_mod_costs, mag_mix_costs, mag_strict_saves = [], [], 0
        op_counts = {"mod": 0, "del": 0, "rew_half": 0, "rew_double": 0}
        lock_classes = {"mod_feasible": 0, "rescued_by_rew_double": 0, "deadlocked": 0}
        exemplars = []
        for a_id, b_id, d0 in cr_pairs_reg:
            pt = st_top.pair(a_id, b_id, missing_policy="exclude")
            rm = _solve_ar_mag(pt, beta, alpha, ("mod",))
            rx = _solve_ar_mag(pt, beta, alpha, ("mod", "del", "rew_half", "rew_double"))
            cm, cx = int(rm.objective_value), int(rx.objective_value)
            mag_mod_costs.append(cm); mag_mix_costs.append(cx)
            mag_strict_saves += int(cx < cm)
            for act in rx.plan:
                k_op = act.action_id if act.kind == "rew" else act.kind
                op_counts[k_op] = op_counts.get(k_op, 0) + 1

            ia, ib = st_top.agent_index(a_id), st_top.agent_index(b_id)
            locked = [
                idx for idx, src_g in enumerate(pt.source_issue_indices)
                if t_unanim[ia, int(src_g)] and t_unanim[ib, int(src_g)]
                and int(st_top.ratings[ia, int(src_g)]) * int(st_top.ratings[ib, int(src_g)]) == -1
            ]
            rl_m = _solve_ar_mag(pt, beta, alpha, ("mod",), locked)
            rl_no_up = _solve_ar_mag(pt, beta, alpha, ("mod", "del", "rew_half"), locked)
            rl_x = _solve_ar_mag(pt, beta, alpha, ("mod", "del", "rew_half", "rew_double"), locked)
            if rl_m.status == SolveStatus.OPTIMAL:
                cls = "mod_feasible"
            elif rl_no_up.status == SolveStatus.OPTIMAL:
                cls = "del_rew_half_feasible"
            elif rl_x.status == SolveStatus.OPTIMAL:
                cls = "rescued_only_by_rew_double"
            else:
                cls = "deadlocked"
            lock_classes[cls] = lock_classes.get(cls, 0) + 1
            if (a_id, b_id) in {("IRN", "ISR"), ("NIC", "USA"), ("PRK", "USA"), ("RUS", "USA"), ("CUB", "USA"), ("SYR", "USA"), ("BLR", "USA"), ("CHN", "USA")}:
                import run_structure as RS
                tot_w = int(np.asarray(pt.weights, dtype=np.int64).sum())
                assert tot_w <= 650, f"Shared topic weight {tot_w} exceeds 650"
                rt_u = solve_greedy_flip(pt, beta=beta, alpha=alpha, operators=("mod",))
                srec = RS.structure(pt, beta, alpha)
                exemplars.append({
                    "pair": f"{a_id}--{b_id}", "d0": round(float(d0), 4),
                    "m_topics": len(pt.issue_ids), "total_shared_weight": tot_w,
                    "unit_k": rt_u.touched_issue_count,
                    "unit_forced_count": int(srec["necessary_core"]),
                    "unit_n_min_supports": srec["n_min_supports"],
                    "unit_topic_share": round(rt_u.touched_issue_count / len(pt.issue_ids), 4),
                    "unit_weight_share": round(_plan_weight_share(pt, rt_u), 4),
                    "mag_mod_cost": cm, "mag_mix_cost": cx,
                    "n_locked_core_topics": len(locked),
                    "locked_regime": cls,
                    "locked_mod_cost": int(rl_m.objective_value) if rl_m.objective_value is not None else None,
                    "locked_mix_cost": int(rl_x.objective_value) if rl_x.objective_value is not None else None,
                })
        regime_studies[label] = {
            "beta": str(beta), "alpha": str(alpha), "n_cr": len(cr_pairs_reg),
            "mag_mod_cost": quartiles(mag_mod_costs),
            "mag_mix_cost": quartiles(mag_mix_costs),
            "mag_strict_saves": mag_strict_saves,
            "mag_strict_saves_pct": round(100.0 * mag_strict_saves / max(1, len(cr_pairs_reg)), 2),
            "mix_operator_counts": op_counts,
            "core_lock_regimes": lock_classes,
            "exemplars": exemplars,
        }

    # Matched 264-pair threshold comparison & lock-threshold sensitivity (v_min in {6, 8, 10})
    issues_df = unga_mask.issue_metadata.copy()
    groups = list(issues_df.groupby("agenda_title", sort=False))
    def _closed_lock_split(pairs_list, beta_v, min_v: int) -> dict[str, int]:
        t_un = np.zeros((unga_mask.n_agents, len(groups)), dtype=bool)
        for t_idx, (_, gdf) in enumerate(groups):
            cols = gdf.index.to_numpy()
            obs_s = unga_mask.observed[:, cols]
            oc = obs_s.sum(axis=1)
            sm = (unga_mask.ratings[:, cols] * obs_s).sum(axis=1)
            t_un[:, t_idx] = (oc >= min_v) & (np.abs(sm) == oc)
        cm_ok, cr2_ok, cd_no = 0, 0, 0
        for a_id, b_id, _ in pairs_list:
            pt = st_top.pair(a_id, b_id, missing_policy="exclude")
            ia, ib = st_top.agent_index(a_id), st_top.agent_index(b_id)
            w = np.asarray(pt.weights, dtype=np.int64)
            W_tot = int(w.sum())
            L_wt = sum(int(w[i]) for i, g in enumerate(pt.source_issue_indices)
                       if t_un[ia, int(g)] and t_un[ib, int(g)] and int(st_top.ratings[ia, int(g)]) * int(st_top.ratings[ib, int(g)]) == -1)
            A_wt = sum(int(w[i]) for i in range(len(w)) if pt.doubled_distances[i] == 0)
            if L_wt <= beta_v * W_tot:
                cm_ok += 1
            elif L_wt <= beta_v * (W_tot + A_wt):
                cr2_ok += 1
            else:
                cd_no += 1
        return {"mod_feasible": cm_ok, "rescued_only_by_rew_double": cr2_ok, "infeasible": cd_no}

    dtrs_264 = RB.cr_pairs(st_top, Fraction(2, 3), "exclude")
    quant_1854 = RB.cr_pairs(st_top, a_top, "exclude")
    return {
        "common_1443_comparison": {
            "resolution_touch_share": quartiles(res_sh),
            "topic_count_share": quartiles(top_cnt_sh),
            "topic_weight_share": quartiles(top_wt_sh),
            "weight_minus_res_share": quartiles([w - r for w, r in zip(top_wt_sh, res_sh)]),
        },
        "regime_studies": regime_studies,
        "matched_264_lock8_by_beta": {
            "quantile_beta_21_325": _closed_lock_split(dtrs_264, b_top, 8),
            "dtrs_beta_1_3": _closed_lock_split(dtrs_264, Fraction(1, 3), 8),
        },
        "quantile_1854_lock_min_votes_sensitivity": {
            str(mv): _closed_lock_split(quant_1854, b_top, mv) for mv in (6, 8, 10)
        },
    }


def run_directional_safe_unga(tl_s: float = 8.0) -> dict:
    """Major 2 & Major 4: Directional MCIE-Safe+ and DTRS (1/3, 2/3) Safe on UNGA."""
    import run_safe_matched as RSM
    unga_neut = SituationTable.load(ROOT / "data/processed/unga_2020_2025_v5_neutral")
    unga_doc = json.loads((ROOT / "results/safe_matched_unga.json").read_text())
    bq = Fraction(unga_doc["unga"]["thresholds"]["beta"])
    aq = Fraction(unga_doc["unga"]["thresholds"]["alpha"])

    seen, q_pairs = set(), []
    for r in unga_doc["unga"]["rows"]:
        if r["kind"] == "running" or (r["a"], r["b"]) in seen:
            continue
        seen.add((r["a"], r["b"]))
        q_pairs.append((r["kind"], r["a"], r["b"]))

    # 1. Non-worsening MCIE-Safe+ on the exact same 10 UNGA pairs under quantile (bq, aq)
    nw_quantile_rows = []
    for kind, a, b in q_pairs:
        for tgt in (Region.AR, Region.NR):
            _, c_loc, acts = RSM.local_plan(unga_neut, a, b, bq, aq, tgt)
            mdl_nw = SafeBudgetModel(unga_neut, a, b, bq, aq, tgt, non_worsening=True)
            ev_def = mdl_nw.evaluate(acts)
            hard = mdl_nw.solve("cost", h=0, time_limit=tl_s)
            hd = mdl_nw.solve("changes", cost_cap=c_loc, time_limit=tl_s)
            hm = mdl_nw.solve("changes", time_limit=tl_s)
            nw_quantile_rows.append({
                "kind": kind, "a": a, "b": b, "target": tgt.value, "c_loc": c_loc,
                "local_worsenings": ev_def["bystander_worsenings"],
                "local_improvements": ev_def["bystander_improvements"],
                "hard_nw_status": hard["status"], "hard_nw_cost": hard.get("cost"),
                "h_dagger_nw": hd.get("objective"), "h_dagger_nw_lb": hd.get("lower_bound"),
                "h_dagger_nw_status": hd["status"],
                "h_min_nw": hm.get("objective"), "h_min_nw_lb": hm.get("lower_bound"),
                "h_min_nw_status": hm["status"],
            })

    # 2. Symmetric Safe & MCIE-Safe+ on matched UNGA pairs under DTRS (1/3, 2/3)
    bd, ad = Fraction(1, 3), Fraction(2, 3)
    dtrs_pairs, n_cr_dtrs = RSM.select_pairs(unga_neut, ad, running=("NIC", "USA"), seed=31)
    # deduplicate preserving order
    seen_d, d_pairs = set(), []
    for kind, a, b in dtrs_pairs:
        if (a, b) not in seen_d:
            seen_d.add((a, b)); d_pairs.append((kind, a, b))
    dtrs_rows = []
    for kind, a, b in d_pairs:
        for tgt in (Region.AR, Region.NR):
            _, c_loc, acts = RSM.local_plan(unga_neut, a, b, bd, ad, tgt)
            ms = SafeBudgetModel(unga_neut, a, b, bd, ad, tgt, non_worsening=False)
            mn = SafeBudgetModel(unga_neut, a, b, bd, ad, tgt, non_worsening=True)
            ev = mn.evaluate(acts)
            hs = ms.solve("cost", h=0, time_limit=tl_s)
            hn = mn.solve("cost", h=0, time_limit=tl_s)
            hds = ms.solve("changes", cost_cap=c_loc, time_limit=tl_s)
            hdn = mn.solve("changes", cost_cap=c_loc, time_limit=tl_s)
            hms = ms.solve("changes", time_limit=tl_s)
            hmn = mn.solve("changes", time_limit=tl_s)
            dtrs_rows.append({
                "kind": kind, "a": a, "b": b, "target": tgt.value,
                "D0": str(ms.D0), "c_loc": c_loc,
                "local_chg": ev["bystander_changes"],
                "local_worsenings": ev["bystander_worsenings"],
                "local_improvements": ev["bystander_improvements"],
                "sym_hard": {"status": hs["status"], "cost": hs.get("cost")},
                "sym_h_dagger": {"obj": hds.get("objective"), "lb": hds.get("lower_bound"), "status": hds["status"]},
                "sym_h_min": {"obj": hms.get("objective"), "lb": hms.get("lower_bound"), "status": hms["status"]},
                "nw_hard": {"status": hn["status"], "cost": hn.get("cost")},
                "nw_h_dagger": {"obj": hdn.get("objective"), "lb": hdn.get("lower_bound"), "status": hdn["status"]},
                "nw_h_min": {"obj": hmn.get("objective"), "lb": hmn.get("lower_bound"), "status": hmn["status"]},
            })
    return {
        "unga_quantile_non_worsening": nw_quantile_rows,
        "unga_dtrs_13_23_n_cr": n_cr_dtrs,
        "unga_dtrs_13_23_rows": dtrs_rows,
    }


def _decode_uci_acts(uid: int, vid: int, r_a: np.ndarray, r_b: np.ndarray, ia: int, ib: int):
    vals = (-1, 0, 1)
    acts = []
    for code, r_self, ag in [(uid, r_a, ia), (vid, r_b, ib)]:
        lo, hi = code % 6561, code // 6561
        for base, part in [(0, lo), (8, hi)]:
            tmp = part
            for t in range(8):
                c = vals[tmp % 3]
                tmp //= 3
                if c != int(r_self[base + t]):
                    acts.append((base + t, ag, c))
    return acts


def run_exact_uci_safe() -> dict:
    """Major 4: Compile exact_uci_safe.c & prove global optima on all 20 UCI Safe instances."""
    import run_safe_matched as RSM
    uci_neut = SituationTable.load(ROOT / "data/processed/uci_1984_neutral")
    uci_doc = json.loads((ROOT / "results/safe_matched_uci.json").read_text())
    bq = Fraction(uci_doc["uci"]["thresholds"]["beta"])
    aq = Fraction(uci_doc["uci"]["thresholds"]["alpha"])

    with tempfile.TemporaryDirectory() as tmpdir:
        lib_path = Path(tmpdir) / "exact_uci_safe.dylib"
        subprocess.run(
            ["clang", "-O3", "-dynamiclib", str(ROOT / "exact_uci_safe.c"), "-o", str(lib_path)],
            check=True,
        )
        lib = ctypes.CDLL(str(lib_path))
        fn = lib.solve_uci_pair_exact
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        fn.restype = None

        R = np.ascontiguousarray(uci_neut.ratings, dtype=np.int8)
        n_ag = uci_neut.n_agents
        results_by_regime = {}
        for reg_label, beta, alpha in [("quantile", bq, aq), ("dtrs_13_23", Fraction(1, 3), Fraction(2, 3))]:
            pairs, n_cr = RSM.select_pairs(uci_neut, alpha, running=None, seed=31)
            reg_of_s = np.array(
                [0 if Fraction(s, 32) <= beta else (2 if Fraction(s, 32) >= alpha else 1) for s in range(33)],
                dtype=np.uint8,
            )
            rows_out = []
            for kind, a, b in pairs:
                ia, ib = uci_neut.agent_index(a), uci_neut.agent_index(b)
                r_a = np.ascontiguousarray(R[ia], dtype=np.int8)
                r_b = np.ascontiguousarray(R[ib], dtype=np.int8)
                bys_idx = [j for j in range(n_ag) if j not in (ia, ib)]
                bys = np.ascontiguousarray(R[bys_idx], dtype=np.int8)
                base_a = np.array([reg_of_s[int(np.abs(R[ia].astype(int) - R[j].astype(int)).sum())] for j in bys_idx], dtype=np.uint8)
                base_b = np.array([reg_of_s[int(np.abs(R[ib].astype(int) - R[j].astype(int)).sum())] for j in bys_idx], dtype=np.uint8)
                s0 = int(np.abs(r_a.astype(int) - r_b.astype(int)).sum())
                for tgt in (Region.AR, Region.NR):
                    _, c_loc, loc_acts = RSM.local_plan(uci_neut, a, b, beta, alpha, tgt)
                    valid_s = [s for s in range(33) if (reg_of_s[s] == 0 if tgt == Region.AR else reg_of_s[s] == 1)]
                    s_lo, s_hi = min(valid_s), max(valid_s)
                    entry = {"kind": kind, "a": a, "b": b, "target": tgt.value, "D0": f"{Fraction(s0, 32)}", "c_loc": c_loc}
                    for mode_name, nw_flag in [("symmetric", 0), ("non_worsening", 1)]:
                        out_chg = np.zeros(17, dtype=np.int32)
                        out_u = np.zeros(17, dtype=np.int32)
                        out_v = np.zeros(17, dtype=np.int32)
                        t_s = time.perf_counter()
                        fn(
                            r_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                            r_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                            bys.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                            len(bys_idx),
                            reg_of_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            base_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            base_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            s0, s_lo, s_hi, nw_flag,
                            out_chg.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            out_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            out_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        )
                        dt_s = round(time.perf_counter() - t_s, 4)
                        mdl = SafeBudgetModel(uci_neut, a, b, beta, alpha, tgt, non_worsening=bool(nw_flag))
                        ev_loc = mdl.evaluate(loc_acts)
                        k_hd = min(range(c_loc + 1), key=lambda k: (int(out_chg[k]), k))
                        k_hm = min(range(17), key=lambda k: (int(out_chg[k]), k))
                        for k_chk in (k_hd, k_hm):
                            acts_w = _decode_uci_acts(int(out_u[k_chk]), int(out_v[k_chk]), r_a, r_b, ia, ib)
                            do_full = (a == pairs[0][1] and b == pairs[0][2] and tgt == Region.AR and k_chk == k_hd)
                            ev_w = mdl.evaluate(acts_w, audit_all=do_full)
                            obs_v = ev_w["bystander_worsenings"] if nw_flag else ev_w["bystander_changes"]
                            assert ev_w["target_reached"] and ev_w["cost"] == k_chk and obs_v == int(out_chg[k_chk])
                        entry[mode_name] = {
                            "local_violations": ev_loc["bystander_worsenings"] if nw_flag else ev_loc["bystander_changes"],
                            "h_dagger": int(out_chg[k_hd]), "h_dagger_cost": int(k_hd),
                            "hard_safe_cost": int(k_hm) if int(out_chg[k_hm]) == 0 else None,
                            "h_min": int(out_chg[k_hm]), "cost_at_h_min": int(k_hm),
                            "pareto_by_k": {str(k): int(out_chg[k]) for k in range(17) if int(out_chg[k]) < 1000000},
                            "solve_seconds": dt_s,
                        }
                    rows_out.append(entry)
            results_by_regime[reg_label] = {"beta": str(beta), "alpha": str(alpha), "n_cr": n_cr, "rows": rows_out}
    return results_by_regime


def main():
    t0 = time.perf_counter()
    out_path = ROOT / "results/ins_review_results.json"
    report = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for key, fn in [
        ("pawlak_middle_east", run_pawlak_middle_east),
        ("uci_mmin5", run_uci_mmin5),
        ("endogeneity_and_dtrs", run_endogeneity_and_dtrs),
        ("semantic_unga_topics", run_semantic_unga_topics),
        ("exact_uci_safe", run_exact_uci_safe),
        ("directional_safe_unga", run_directional_safe_unga),
    ]:
        if key in report:
            print(f"[SKIP] {key} (already cached)", flush=True)
            continue
        ts = time.perf_counter()
        print(f"[RUN] {key} ...", flush=True)
        report[key] = fn()
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[DONE] {key} in {time.perf_counter() - ts:.2f}s", flush=True)
    report["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {out_path} in {report['total_wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
