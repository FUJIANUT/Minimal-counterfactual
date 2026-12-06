# Minimal-counterfactual — Minimal Counterfactual Issue Explanations for Three-Way Conflict Analysis

Reproducible solver package, processed benchmark tables, and verification scripts for
*"Minimal counterfactual issue explanations for targeted agent-pair region transitions in three-way conflict analysis"*
(Chunmao Jiang and Runze Yan).

Given a pair of agents currently classified as being in **conflict**, the MCIE problem asks
for a minimum-cardinality or minimum-cost set of actionable issue interventions (attitude
modification, issue deletion, finite-level reweighting) that moves the pair into a requested
**neutrality** or **alliance** region. Regions use the standard three-way boundaries

```
AR (alliance):    D <= beta
NR (neutrality):  beta < D < alpha
CR (conflict):    D >= alpha
```

This repository contains the exact and approximation solvers (`GreedyFlip`, `GridDP`,
`FixedBandNR`, `UnitModNR`, `Cost-DP`, `Cost-FPTAS`, exact `ILP`, `SafeBudgetModel` for
symmetric Safe and directional non-worsening `MCIE-Safe+`, and the C 16-bit submask zeta
solver `SOS-Safe` in `exact_uci_safe.c`), the data-preparation pipeline and SHA-256
verification manifest for two public voting datasets, the threshold protocols, the
heuristic and genetic baselines, and the scripts that regenerate every reported table,
witness, and figure.

## Repository layout

```
src/mcie/                 solver package (model, solvers, data loaders, thresholds, baselines, CLI)
exact_uci_safe.c          C 16-bit submask SOS solver proving global exact UCI Safe/Safe+ frontiers
tests/                    pytest regression suite (66 tests vs. brute force, ILP, and full-table audits)
configs/                  experiment configurations (datasets, thresholds, runs)
data/processed/           ready-to-run processed UCI 1984 and UNGA 2020--2025 (v5) tables
manifests/                SHA-256 checksums for processed tables (processed_tables.sha256)
run_formal.py             threshold protocol, cross-solver agreement, robustness, hard Safe study
run_baselines.py          adapted heuristics + concession-fairness comparison
run_scaling.py            synthetic complexity scaling
run_extended.py           genetic baseline, population-scale side effects/multiplicity, accuracy band
run_costdp.py             Cost-DP and Cost-FPTAS evaluation on UNGA and UCI pairs
run_timing.py             repeated wall-clock timings across top-conflict pairs
run_stats.py              log-log scaling fits and confidence intervals
run_structure.py          minimum-support structure, forced issues, and support counts
run_safe_matched.py       matched budgeted/hard MCIE-Safe study on UNGA and UCI
run_safe_frontiers.py     cost-versus-safety Pareto frontiers on neutrality instances
run_revision_extras.py    menu ablations, robustness cost sweeps, cost-draw replications, ECDF tables
run_revision_checks.py    dataset counts, Cost-DP/FPTAS repeated timings, exhaustive regressions
run_supplements.py        UnitModNR timings and agreement, UCI binary vs. ternary NR, hard cost
                          benchmarks, exact LP-bound overhead, UNGA salience weighting, Safe
                          side/support distributions, UCI Safe re-solves, mask-policy Safe,
                          and full-table witness export
run_fable5_checks.py      fixed-bandwidth NR, Safe reductions, 34 Farkas certificates, thematic UNGA
run_ins_review_experiments.py
                          Pawlak 1998 Middle East benchmark, UCI m_min=5 overlap & DTRS regimes,
                          post-intervention quantile endogeneity audit, 174-topic UNGA magnitude
                          menus/upward reweighting/core-interest locks, global exact UCI SOS-Safe,
                          and directional non-worsening MCIE-Safe+ on UNGA & UCI
exact_uci_safe.c          C 16-bit submask SOS solver proving global exact UCI Safe/Safe+ frontiers
verify_repro.py           fast (~2 min) end-to-end verification of a matched Safe case and the
                          heterogeneous-cost comparison
make_figures.py           regenerate the experimental figures from results/*.json
results/*.json            summary results behind the figures and tables, including
                          results/safe_witness_nic_usa.json, results/farkas_certificates_34.json,
                          results/unga_thematic_case_studies.json, and results/ins_review_results.json
```

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[test]'
pytest                                   # 66 regression tests
```

Without installing, prefix commands with `PYTHONPATH=src python3 -m mcie.cli`.

## Fast end-to-end verification

From a clean checkout with processed tables prepared (or verified via `manifests/processed_tables.sha256`), a single command verifies all 17 table checksums, reproduces and audits the matched Safe cases `NIC--USA` (local optima, side swap, hard-Safe infeasibility, and the stored witnesses re-audited over all 18,527 bystander pairs) and `FSM--SYR` (live budgeted solves), and recomputes the heterogeneous-cost `Cost-DP` / `ILP` / `Cost-FPTAS` / ranking-rule comparison on the 38 UNGA and 40 UCI pairs (~2 minutes):

```bash
PYTHONPATH=src pytest -q
PYTHONPATH=src python3 verify_repro.py
```

Expected output from `verify_repro.py` (Python 3.12.10, NumPy 2.4.6, SciPy 1.17.1):

```text
[SHA-256] Verified 17/17 files in manifests/processed_tables.sha256
[Matched Safe check] OK | UNGA neutral thresholds=(183/1300, 118/325) | NIC-USA AR(445: def=150, swap=135, safe_audit_18527=41), NR(301: def=147, safe_audit_18527=1), hard=INFEASIBLE | FSM-SYR live h_dagger: AR=2, NR=2
[Cost comparison UNGA] Cost-DP==ILP 38/38 | CSR mean/max=1.132/1.224 | Cost-Ratio mean/max=1.001/1.004 | FPTAS(1/2) exact=36/38, max=1.0161 | FPTAS(1/4) exact=38/38, max=1.0000
[Cost comparison UCI] Cost-DP==ILP 40/40 | CSR mean/max=1.486/1.923 | Cost-Ratio mean/max=1.000/1.000 | FPTAS(1/2) exact=40/40, max=1.0000 | FPTAS(1/4) exact=40/40, max=1.0000
```

## Reproducing the results

```bash
# UCI (public, auto-fetched)
mcie data fetch-uci
mcie data prepare-uci --unknown-policy mask
mcie data prepare-uci --unknown-policy neutral

# UNGA (see "Data" below — download once manually, then register+prepare)
mcie data register-unga --source-file /path/to/2026_02_06_ga_voting.csv
mcie data prepare-unga --nonvoting-policy mask
mcie data prepare-unga --nonvoting-policy neutral

# Verify processed tables against recorded checksums
(cd data/processed && shasum -a 256 -c ../../manifests/processed_tables.sha256)

# Core experiments and supplementary verification
PYTHONPATH=src python3 run_formal.py
PYTHONPATH=src python3 run_baselines.py
PYTHONPATH=src python3 run_scaling.py
PYTHONPATH=src python3 run_extended.py
PYTHONPATH=src python3 run_costdp.py
PYTHONPATH=src python3 run_timing.py
PYTHONPATH=src python3 run_stats.py         # or a subset of parts, e.g. run_stats.py R1 R2
PYTHONPATH=src python3 run_structure.py
PYTHONPATH=src python3 run_safe_matched.py
PYTHONPATH=src python3 run_safe_frontiers.py
PYTHONPATH=src python3 run_revision_extras.py
PYTHONPATH=src python3 run_revision_checks.py
PYTHONPATH=src python3 run_supplements.py   # after run_timing.py and run_stats.py; or name stages
PYTHONPATH=src python3 run_fable5_checks.py # fixed-bandwidth NR, Safe reductions, 34 Farkas certificates, thematic UNGA
PYTHONPATH=src python3 make_figures.py       # writes ../latex/figures/fig_*.pdf
```

Reference environment for the reported timings: Apple M4 Max, macOS 26.5, CPython 3.12,
NumPy 2.4, SciPy 1.17 (bundled HiGHS via `scipy.optimize.milp`). All region tests,
thresholds, gains, LP lower bounds, and plan evaluations use exact `fractions.Fraction`
arithmetic, so numeric results and optimality checks are platform-independent; only
wall-clock times depend on hardware.

## Data

Ready-to-run processed voting matrices (`data/processed/`, verified by `manifests/processed_tables.sha256`) and the raw UCI 1984 dataset (`data/raw/uci/`) are included directly in this repository so `pytest` and `verify_repro.py` run immediately after cloning. To rebuild `data/processed/` from raw sources:

**UCI Congressional Voting Records** — [dataset page](https://archive.ics.uci.edu/dataset/105/congressional%2Bvoting%2Brecords),
DOI `10.24432/C5C01P`, CC BY 4.0. `mcie data fetch-uci` downloads it automatically.
Expected `house-votes-84.data` SHA-256:
`c87c14110a5ba91d4a1e313ec7392824458152bf071fa5f5452340488337936e`
(435 rows, 16 issues; `y -> +1`, `n -> -1`, `? -> 0`; masked or neutral).

**UN General Assembly voting data** — [UN Dag Hammarskjöld Library record 4060887](https://digitallibrary.un.org/record/4060887/),
Version 5 (February 2026, through 2025-12-30). The full 348 MB raw CSV (`1946--2025`) is not included due to repository size limits and UNDL terms prohibiting automated scraping; download `2026_02_06_ga_voting.csv` manually in a browser if regenerating `data/processed/unga_2020_2025_v5_*` via `mcie data register-unga`. Expected `2026_02_06_ga_voting.csv` SHA-256:
`9b8ddbee7490d9e31aa1b2f852c0b074ff58afd9e4bb67e629bcddbdde7852f1`
(codes `Y -> +1`, `N -> -1`, `A -> 0` observed; `X -> 0` unobserved under `mask`, observed
under the `neutral` sensitivity variant). The official v5 snapshot yields 193 x 650 for
2020--2025. Checksums for all 17 generated artifacts under `data/processed/` are recorded in
`manifests/processed_tables.sha256`.

Required UN citation:

> United Nations Dag Hammarskjöld Library, General Assembly Voting Data, United Nations,
> version 5 (February 2026), 2026, downloaded from https://digitallibrary.un.org/record/4060887,
> [download date].

## Solver scope

- **GreedyFlip** — exact for unit-cost, single-pair AR instances in `O(mL + m log m)`;
  keeps a positive-weight action on gain ties, rejects the empty agenda, and recomputes gains
  at `max(0, beta - eps)` for transition-robust plans.
- **GridDP** — exact for finite-menu NR instances on integer weights in `O(mLH^2)` (`O(mLH)`
  for `mod`-only); tracks `(W, N2)` with `N2 = 2*sum(w*d)` and checks strict open-band
  inequalities with exact rationals.
- **FixedBandNR** — exact `O(mL + m log m + L^{floor(1/omega)} log m)` solver for positive-weight,
  unit-cost modification neutrality with threshold gap `omega = alpha - beta > 0`; separates
  at most `floor(1/omega)` heavy issues (`w_t >= omega * W`) via an explicit iterative stack
  and resolves light issues by sorted prefix-sum binary search (delegating equal-weight agendas
  to `UnitModNR` in `O(m)`).
- **UnitModNR** — exact closed-form `O(m)` solver for equal-weight, unit-cost modification
  neutrality (supports both ternary `{-1, 0, +1}` and binary `{-1, +1}` rating menus).
- **Cost-DP** — exact `O(mL*Delta)` dynamic program for heterogeneous-cost AR instances on
  integer-weighted tables (arbitrary-precision `int` fallback avoids overflow on large costs).
- **Cost-FPTAS** — `(1 + eta)`-approximation for heterogeneous-cost AR instances in
  `O(mL log(mL) + L m^3 / eta)` operations without gain scaling; uses an exact rational
  lower-convex-hull LP cover bound with dual certificate verification and a rational DP fallback.
- **ILP** — SciPy's bundled HiGHS for single-pair AR/NR comparators; open NR boundaries
  integerized via cleared denominators (`>= 1` / `<= -1`); every incumbent independently
  re-evaluated in exact rational arithmetic.
- **SafeBudgetModel (`ILP-Safe`)** — hard (`h = 0`) and budgeted (`h >= 0`) bystander-preserving
  solver supporting complete tables (`missing_policy="error" | "neutral"`) and masked tables
  (`missing_policy="exclude"`), optional concession balance (`|n_a* - n_b*| <= 1`), incident-pair
  formulation with optional full-table `audit_all=True` verification.

## License

Code is released under the MIT License (see `LICENSE`). The UCI dataset (CC BY 4.0) and derived 2020--2025 UN General Assembly matrices (Copyright United Nations; non-commercial academic attribution) retain their respective source licenses.
