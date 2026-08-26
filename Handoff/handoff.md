# Handoff: Refined Wreathed Hilbert Series Subgroups

**Date:** 2026-08-26

## Completed Work
* Tracked down the root cause of the "fractional coefficients" bug in the refined evaluation of wreathed Hilbert Series for sub-groups.
* Traced the issue to `mqtools/hilbert_series/branches/coulomb_sub.py` where `_evaluate_hs_twisted_element` was independently choosing `cycle_to_fix` when `decoupling_node = None`. This caused different sub-branches to evaluate fugacities on incompatible bases (e.g. one eliminating `z0`, the other eliminating cycle `(0,4,6)`).
* Fixed this by forcing `_average_twisted_hs` to determine the `get_best_cut_vertex` node **globally** and passing it down to all subgroup evaluation elements.
* Verified the solution on Affine D5 (10 subgroups) and Affine E6 (6 subgroups), establishing perfect parity between the unrefined and the $z=1$ refined values. No fractional coefficients remain.

## Current Project State
* The codebase now correctly evaluates unrefined and refined series for ZN wreathed groups with subquivers accurately preserving fugacity parity across topological twists.
* We saved the tests in `tests/wreathed_parity_checks.md`.
* Removed local debug prints.

## Pending Blockers
* None for this specific issue.

## Explicit Next Steps
* Implement integration of these specific calculations directly into any UI elements or broader data pipelines if needed.
* Standardize similar decoupling_node default fallback loops across other branches if applicable.
