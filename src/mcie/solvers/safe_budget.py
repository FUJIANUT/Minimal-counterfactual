"""Budgeted MCIE-Safe with modification-only menus (hard Safe is the budget h = 0).

Decision variables: x_v = 1 if cell (agent, issue) of a target agent is set to a new
rating (at most one action per issue), and y_p = 1 if bystander pair p is allowed to
leave its original region. With modifications of the two target agents only, a pair
that contains neither target agent keeps its ratings and therefore its region, so only
the 2(n - 2) pairs incident to a target agent receive rows. Each region condition of an
incident pair is an integer linear inequality in x (threshold excess with cleared
denominators); it is relaxed by M_p y_p, where M_p is an exact bound computed from the
largest per-issue coefficient change. Every returned plan is re-evaluated exactly on the
full table: the target region, the number of incident pairs whose region changed, and
the assertion that no other pair changed.
"""

from __future__ import annotations

from fractions import Fraction
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, milp

from ..model import Region, classify_degree, integerize_weights, validate_thresholds
from .ilp import _milp_options, _pair_state, _sparse_constraints


class SafeBudgetModel:
    def __init__(
        self,
        situation,
        agent_a,
        agent_b,
        beta,
        alpha,
        target,
        missing_policy="error",
        *,
        non_worsening: bool = False,
    ):
        self.beta, self.alpha = validate_thresholds(beta, alpha)
        self.target = target if isinstance(target, Region) else Region(str(target).upper())
        if self.target not in (Region.AR, Region.NR):
            raise ValueError("target must be AR or NR")
        if missing_policy not in {"error", "neutral", "exclude"}:
            raise ValueError("missing_policy must be error, neutral, or exclude")
        if missing_policy == "error" and not situation.observed.all():
            raise ValueError("a complete table is required")
        self.missing_policy = missing_policy
        self.non_worsening = bool(non_worsening)
        self.st = situation
        self.ia, self.ib = situation.agent_index(agent_a), situation.agent_index(agent_b)
        self.R = np.asarray(situation.ratings, dtype=np.int64)
        self.obs = (
            np.ones_like(self.R, dtype=bool)
            if missing_policy == "neutral"
            else np.asarray(situation.observed, dtype=bool)
        )
        self.w = np.asarray(integerize_weights(situation.weights), dtype=np.int64)
        self.n, self.m = self.R.shape
        self.target_active = self.obs[self.ia] & self.obs[self.ib]
        if not self.target_active.any():
            raise ValueError("target pair has no commonly observed issues")
        _, _, self.D0 = _pair_state(self.R, self.target_active, self.w, self.ia, self.ib)
        if classify_degree(self.D0, self.beta, self.alpha) != Region.CR:
            raise ValueError("target pair is not in the conflict region")
        self.xvars = [
            (t, src, r)
            for t in range(self.m)
            for src in (self.ia, self.ib)
            if self.obs[src, t]
            for r in (-1, 0, 1)
            if r != self.R[src, t]
        ]
        self.nx = len(self.xvars)
        all_incident = [
            tuple(sorted((k, j)))
            for k in (self.ia, self.ib)
            for j in range(self.n)
            if j not in (self.ia, self.ib)
        ]
        self.incident = []
        self.unclassified_incident = 0
        self.base_region = {}
        self.rows, self.lo, self.hi = [], [], []
        by_issue = {}
        for v, (t, _, _) in enumerate(self.xvars):
            by_issue.setdefault(t, []).append(v)
        self.by_issue = by_issue
        for t, vs in by_issue.items():
            self._add({v: 1 for v in vs}, -np.inf, 1)
        self._add_target()
        zero_rows = 0
        self.all_incident_base_region = {}
        for left, right in all_incident:
            pair_active = self.obs[left] & self.obs[right]
            if not pair_active.any():
                self.unclassified_incident += 1
                continue
            _, _, d = _pair_state(self.R, pair_active, self.w, left, right)
            reg = classify_degree(d, self.beta, self.alpha)
            self.all_incident_base_region[(left, right)] = reg
            if self.non_worsening and reg == Region.CR:
                continue
            p_index = len(self.incident)
            self.incident.append((left, right))
            self.base_region[(left, right)] = reg
            y = self.nx + p_index
            if reg == Region.AR:
                b, dl = self._linear(left, right, self.beta, pair_active)
                M = max(0, b + self._ext(dl, max))
                zero_rows += int(not dl)
                self._add({**dl, y: -M}, -np.inf, -b)
            elif reg == Region.CR:
                b, dl = self._linear(left, right, self.alpha, pair_active)
                M = max(0, -(b + self._ext(dl, min)))
                zero_rows += int(not dl)
                self._add({**dl, y: M}, -b, np.inf)
            else:
                if not self.non_worsening:
                    b1, d1 = self._linear(left, right, self.beta, pair_active)
                    M1 = max(0, 1 - (b1 + self._ext(d1, min)))
                    self._add({**d1, y: M1}, 1 - b1, np.inf)
                    zero_rows += int(not d1)
                b2, d2 = self._linear(left, right, self.alpha, pair_active)
                M2 = max(0, b2 + self._ext(d2, max) + 1)
                self._add({**d2, y: -M2}, -np.inf, -1 - b2)
                zero_rows += int(not d2)
        self.ny = len(self.incident)
        self.nv = self.nx + self.ny
        self.n_bystanders = self.n * (self.n - 1) // 2 - 1
        nr_rows = sum(1 for p in self.base_region.values() if p == Region.NR)
        self.size = {
            "x_variables": self.nx,
            "y_variables": self.ny,
            "rows_built": len(self.rows),
            "incident_pairs": self.ny,
            "unclassified_incident_pairs": self.unclassified_incident,
            "bystander_pairs": self.n_bystanders,
            "rows_with_nonzero_x": len(self.rows) - zero_rows,
            "incident_rows_all_zero": zero_rows,
            "nr_incident_pairs": nr_rows,
        }

    # ------------------------------------------------------------------ model pieces
    def _add(self, row, lo, hi):
        self.rows.append({k: v for k, v in row.items() if v})
        self.lo.append(lo)
        self.hi.append(hi)

    def _linear(self, left, right, q, active):
        idx = np.flatnonzero(active)
        q_den, q_num = int(q.denominator), int(q.numerator)
        score_by_t = {}
        total_score = 0
        for t_np in idx:
            t = int(t_np)
            wt = int(self.w[t])
            d2_t = abs(int(self.R[left, t]) - int(self.R[right, t]))
            sc = q_den * wt * d2_t - 2 * q_num * wt
            score_by_t[t] = sc
            total_score += sc
        out = {}
        for v, (t, src, r) in enumerate(self.xvars):
            if not active[t] or src not in (left, right):
                continue
            lr = r if src == left else int(self.R[left, t])
            rr = r if src == right else int(self.R[right, t])
            wt = int(self.w[t])
            new = q_den * wt * abs(lr - rr) - 2 * q_num * wt
            if new != score_by_t[t]:
                out[v] = new - score_by_t[t]
        return total_score, out

    def _ext(self, deltas, pick):
        total = 0
        for t, vs in self.by_issue.items():
            vals = [deltas.get(v, 0) for v in vs] + [0]
            total += pick(vals)
        return total

    def _add_target(self):
        if self.target == Region.AR:
            b, dl = self._linear(self.ia, self.ib, self.beta, self.target_active)
            self._add(dl, -np.inf, -b)
        else:
            b1, d1 = self._linear(self.ia, self.ib, self.beta, self.target_active)
            self._add(d1, 1 - b1, np.inf)
            b2, d2 = self._linear(self.ia, self.ib, self.alpha, self.target_active)
            self._add(d2, -np.inf, -1 - b2)

    # ------------------------------------------------------------------ solving
    def solve(self, objective, *, h=None, cost_cap=None, balance_concessions=False, time_limit=600):
        """objective: 'cost' (number of modified cells) or 'changes' (sum of y)."""
        rows, lo, hi = list(self.rows), list(self.lo), list(self.hi)
        if h is not None:
            rows.append({self.nx + p: 1 for p in range(self.ny)}); lo.append(-np.inf); hi.append(h)
        if cost_cap is not None:
            rows.append({v: 1 for v in range(self.nx)}); lo.append(-np.inf); hi.append(cost_cap)
        if balance_concessions:
            rows.append({
                v: (1 if src == self.ia else -1)
                for v, (_, src, _) in enumerate(self.xvars)
            })
            lo.append(-1)
            hi.append(1)
        c = np.zeros(self.nv)
        if objective == "cost":
            c[: self.nx] = 1
        else:
            c[self.nx:] = 1
        t0 = perf_counter()
        max_coeff = max((abs(int(v)) for row in rows for v in row.values()), default=0)
        max_bound = max(
            [abs(int(round(b))) for b in lo if np.isfinite(b)]
            + [abs(int(round(b))) for b in hi if np.isfinite(b)],
            default=0,
        )
        limit_val = max(max_coeff, max_bound)
        if limit_val >= 2**53 or limit_val >= 10**15:
            return {
                "status": "MODEL_ERROR",
                "milp_status": 4,
                "seconds": perf_counter() - t0,
                "message": f"integerized MILP value {limit_val} exceeds IEEE-754/HiGHS float64 limit",
                "max_abs_coeff": max_coeff,
                "max_abs_bound": max_bound,
            }
        res = milp(c=c, integrality=np.ones(self.nv, dtype=np.int8), bounds=Bounds(np.zeros(self.nv), np.ones(self.nv)),
                   constraints=_sparse_constraints(rows, lo, hi, self.nv),
                   options=_milp_options(time_limit=time_limit, mip_rel_gap=0.0, node_limit=None))
        secs = perf_counter() - t0
        out = {"milp_status": int(res.status), "seconds": secs, "message": str(res.message)}
        bound = getattr(res, "mip_dual_bound", None)
        if bound is not None and np.isfinite(bound):
            # objective coefficients are integers, so the optimum is at least ceil(bound - tolerance)
            out["lower_bound"] = int(np.ceil(bound - 1e-6))
        if res.x is None:
            msg_lc = str(res.message).lower()
            if "model error" in msg_lc or "error" in msg_lc or res.status == 4:
                out["status"] = "MODEL_ERROR"
            elif res.status == 2 and "infeasible" in msg_lc:
                out["status"] = "INFEASIBLE"
            elif res.status == 1:
                out["status"] = "TIME_LIMIT"
            else:
                out["status"] = "ERROR"
            return out
        x = res.x[: self.nx] > 0.5
        actions = [self.xvars[v] for v in np.flatnonzero(x)]
        out.update(self.evaluate(actions))
        out["actions"] = [
            {
                "issue_index": int(t),
                "issue_id": self.st.issue_ids[t],
                "agent_index": int(src),
                "agent_id": self.st.agent_ids[src],
                "old_rating": int(self.R[src, t]),
                "new_rating": int(r),
            }
            for t, src, r in actions
        ]
        out["status"] = "OPTIMAL" if res.status == 0 else "TIME_LIMIT_FEASIBLE"
        out["objective"] = int(round(res.fun))
        out["y_sum"] = int(round(float(res.x[self.nx:].sum())))
        return out

    def evaluate(self, actions, *, audit_all=False):
        """Exact re-evaluation of a plan given as (issue, agent, new rating) triples."""
        C = self.R.copy()
        issues = set()
        for t, src, r in actions:
            if t in issues:
                raise ValueError("two actions on one issue")
            if not self.obs[src, t]:
                raise ValueError("cannot modify an unobserved cell")
            issues.add(t)
            C[src, t] = r
        _, _, Dp = _pair_state(C, self.target_active, self.w, self.ia, self.ib)
        reg_rank = {Region.AR: 0, Region.NR: 1, Region.CR: 2}
        changed = 0
        worsened = 0
        improved = 0
        for (left, right), reg in self.all_incident_base_region.items():
            pair_active = self.obs[left] & self.obs[right]
            _, _, d = _pair_state(C, pair_active, self.w, left, right)
            new_reg = classify_degree(d, self.beta, self.alpha)
            if new_reg != reg:
                changed += 1
                if reg_rank[new_reg] > reg_rank[reg]:
                    worsened += 1
                else:
                    improved += 1
        rows_changed = np.flatnonzero((C != self.R).any(axis=1)).tolist()
        assert set(rows_changed) <= {self.ia, self.ib}, "only target agents may change"
        out = {
            "cost": len(actions),
            "post_degree": str(Dp),
            "post_region": classify_degree(Dp, self.beta, self.alpha).value,
            "target_reached": classify_degree(Dp, self.beta, self.alpha) == self.target,
            "bystander_changes": changed,
            "bystander_worsenings": worsened,
            "bystander_improvements": improved,
        }
        if audit_all:
            total_changed = 0
            audited_pairs = 0
            target_pair = tuple(sorted((self.ia, self.ib)))
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    if (i, j) == target_pair:
                        continue
                    pair_active = self.obs[i] & self.obs[j]
                    if not pair_active.any():
                        continue
                    audited_pairs += 1
                    _, _, d0 = _pair_state(self.R, pair_active, self.w, i, j)
                    _, _, d1 = _pair_state(C, pair_active, self.w, i, j)
                    if classify_degree(d0, self.beta, self.alpha) != classify_degree(d1, self.beta, self.alpha):
                        total_changed += 1
            out["full_table_audited_bystanders"] = audited_pairs
            out["full_table_bystander_changes"] = total_changed
            assert total_changed == changed, "non-incident bystander changed region"
        return out
