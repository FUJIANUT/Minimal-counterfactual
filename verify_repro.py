"""Fast end-to-end verification of a matched Safe case and the cost-sensitive comparison.

Intended for clean-checkout reproducibility checks (completes in about 2 minutes):
1. Prints reference Python/NumPy/SciPy versions and verifies all 17 SHA-256 digests in
   manifests/processed_tables.sha256.
2. Reconstructs the matched-Safe quantile thresholds on unga_2020_2025_v5_neutral, verifies NIC--USA local
   optima (AR 445 -> 150 default / 135 swapped changes; NR 301 -> 147), hard-Safe
   infeasibility, and full-table 18,527-pair audit of results/safe_witness_nic_usa.json
   (AR 41 changes; NR 1 change), plus live HiGHS budgeted solves for FSM--SYR (h_dagger = 2).
3. Reproduces the heterogeneous-cost comparison on the 38 UNGA and 40 UCI
   conflict pairs (seed 17), verifying 38/38 and 40/40 Cost-DP vs. ILP agreement and
   (1 + eta)OPT guarantees for Cost-FPTAS (eta in {1/2, 1/4}) alongside ranking rules.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from mcie import baselines as B
from mcie import thresholds as T
from mcie.model import Region, SituationTable
from mcie.solvers import solve_cost_dp, solve_cost_fptas, solve_pair_ilp
from mcie.solvers.safe_budget import SafeBudgetModel
import run_baselines as RB
import run_safe_matched as RSM

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
MANIFEST = ROOT / "manifests" / "processed_tables.sha256"
WITNESS_PATH = ROOT / "results" / "safe_witness_nic_usa.json"


def verify_sha256() -> int:
    lines = [ln.strip() for ln in MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        digest, rel = ln.split(None, 1)
        target = PROC / rel.lstrip("./")
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        assert got == digest, f"SHA-256 mismatch for {rel}: expected {digest}, got {got}"
    return len(lines)


def verify_matched_safe_case() -> None:
    st = SituationTable.load(PROC / "unga_2020_2025_v5_neutral")
    degs = T.exact_pairwise_degrees(st, missing_policy="error", skip_empty_pairs=False)
    q = T.quantile_thresholds(degs, lower_quantile="1/3", upper_quantile="9/10")
    beta, alpha = q.beta, q.alpha
    assert beta == Fraction(183, 1300) and alpha == Fraction(118, 325)

    witness = json.loads(WITNESS_PATH.read_text(encoding="utf-8"))
    for tgt, exp_cost, exp_def, exp_safe in ((Region.AR, 445, 150, 41), (Region.NR, 301, 147, 1)):
        status, c_loc, acts = RSM.local_plan(st, "NIC", "USA", beta, alpha, tgt)
        assert status == "OPTIMAL" and c_loc == exp_cost
        model = SafeBudgetModel(st, "NIC", "USA", beta, alpha, tgt)
        ev_def = model.evaluate(acts)
        assert ev_def["target_reached"] and ev_def["bystander_changes"] == exp_def
        if tgt == Region.AR:
            swapped = [
                (t, model.ib if src == model.ia else model.ia, int(model.R[src, t]))
                for t, src, _ in acts
            ]
            assert model.evaluate(swapped)["bystander_changes"] == 135

        hard = model.solve("cost", h=0, time_limit=60)
        assert hard["status"] == "INFEASIBLE"

        w_acts = [
            (int(a["issue_index"]), int(a["agent_index"]), int(a["new_rating"]))
            for a in witness[tgt.value]["actions"]
        ]
        ev_w = model.evaluate(w_acts, audit_all=True)
        assert ev_w["target_reached"]
        assert ev_w["cost"] == exp_cost
        assert ev_w["full_table_audited_bystanders"] == 18527
        assert ev_w["full_table_bystander_changes"] == exp_safe

    # Live budgeted Safe check on FSM--SYR (fast proven optima h_dagger = 2 for both targets)
    for tgt, cap, exp_hd in ((Region.AR, 337, 2), (Region.NR, 122, 2)):
        mf = SafeBudgetModel(st, "FSM", "SYR", beta, alpha, tgt)
        hd = mf.solve("changes", cost_cap=cap, time_limit=60)
        assert hd["status"] == "OPTIMAL" and hd["objective"] == exp_hd and hd["bystander_changes"] == exp_hd

    print(
        "[Matched Safe check] OK | UNGA neutral thresholds=(183/1300, 118/325) | "
        "NIC-USA AR(445: def=150, swap=135, safe_audit_18527=41), "
        "NR(301: def=147, safe_audit_18527=1), hard=INFEASIBLE | "
        "FSM-SYR live h_dagger: AR=2, NR=2"
    )


def verify_cost_comparison() -> None:
    specs = (
        ("unga", "unga_2020_2025_v5_mask", Fraction(13, 174), Fraction(381, 1106)),
        ("uci", "uci_1984_mask", Fraction(1, 3), Fraction(5, 6)),
    )
    for ds, name, beta, alpha in specs:
        st = SituationTable.load(PROC / name)
        cr = RB.cr_pairs(st, alpha, "exclude")
        sampled = RB.sample_pairs(cr, n_strata=20, n_random=20, seed=17)
        agree, csr_ratios, cr_ratios = 0, [], []
        fp_hits = {Fraction(1, 2): 0, Fraction(1, 4): 0}
        fp_max = {Fraction(1, 2): 0.0, Fraction(1, 4): 0.0}
        for a, b, _, _ in sampled:
            pair = st.pair(a, b, missing_policy="exclude")
            ic = RB.issue_cost_vector(pair.issue_ids)
            ilp = solve_pair_ilp(pair, target="AR", beta=beta, alpha=alpha, operators=("mod",), issue_costs=ic)
            dp = solve_cost_dp(pair, beta=beta, alpha=alpha, operators=("mod",), issue_costs=ic)
            assert ilp.status.value == dp.status.value == "OPTIMAL"
            assert ilp.objective_value == dp.objective_value
            agree += 1
            opt = dp.objective_value

            csr = B.conflict_score_ranking(pair, beta=beta, alpha=alpha, target="AR", issue_costs=ic)
            cr_rule = B.zhai_cost_ratio(pair, beta=beta, alpha=alpha, target="AR", issue_costs=ic)
            assert csr.reached and cr_rule.reached
            csr_ratios.append(float(csr.cost / opt))
            cr_ratios.append(float(cr_rule.cost / opt))

            for eps in (Fraction(1, 2), Fraction(1, 4)):
                fp = solve_cost_fptas(pair, beta=beta, alpha=alpha, eps=eps, operators=("mod",), issue_costs=ic)
                assert fp.status.value in ("OPTIMAL", "APPROX_FEASIBLE") and fp.validation["valid"]
                if fp.status.value == "OPTIMAL":
                    assert fp.objective_value == opt
                ratio = fp.objective_value / opt
                assert ratio <= 1 + eps
                if fp.objective_value == opt:
                    fp_hits[eps] += 1
                fp_max[eps] = max(fp_max[eps], float(ratio))

        n = len(sampled)
        print(
            f"[Cost comparison {ds.upper()}] Cost-DP==ILP {agree}/{n} | "
            f"CSR mean/max={sum(csr_ratios)/n:.3f}/{max(csr_ratios):.3f} | "
            f"Cost-Ratio mean/max={sum(cr_ratios)/n:.3f}/{max(cr_ratios):.3f} | "
            f"FPTAS(1/2) exact={fp_hits[Fraction(1,2)]}/{n}, max={fp_max[Fraction(1,2)]:.4f} | "
            f"FPTAS(1/4) exact={fp_hits[Fraction(1,4)]}/{n}, max={fp_max[Fraction(1,4)]:.4f}"
        )


def main() -> None:
    t0 = time.perf_counter()
    print(f"Environment: Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    n_files = verify_sha256()
    print(f"[SHA-256] Verified {n_files}/{n_files} files in manifests/processed_tables.sha256")
    verify_matched_safe_case()
    verify_cost_comparison()
    print(f"Completed verify_repro.py in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
